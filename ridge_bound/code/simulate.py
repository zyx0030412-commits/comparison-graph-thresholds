"""Run from the workspace with python code/simulate.py check (or run)."""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import csv
import json
import sys
import time
import gzip
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.linalg import solve
from scipy.special import expit

OUT = Path(__file__).resolve().parents[1] / "results"
GRID = np.logspace(-8, 0, 20)
NODES, WEIGHTS = leggauss(64)
LOGIT = np.log(4)
ROOT_PI = np.sqrt(np.pi)


def risk(r):
    # Integrate the exponentially decaying remainder on the positive normal axis.
    upper = np.minimum(12., 36 / np.maximum(np.sqrt(2) * r, 1e-200))
    x = upper[..., None] * (NODES + 1) / 2
    rem = np.exp(-x*x/2) * np.log1p(np.exp(-np.sqrt(2)*r[..., None]*x))
    return r / ROOT_PI + upper / np.sqrt(2*np.pi) * (rem @ WEIGHTS)


def path(q, seed, check=False):
    rng = np.random.default_rng(seed)
    A = np.sqrt(2) * rng.normal(size=(q, q))
    target = rng.choice([.2, .8], size=q)
    logits = np.where(target > .5, LOGIT, -LOGIT)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    projected = U.T @ logits
    out = np.empty((20, 2))
    previous = np.zeros(q)
    worst = 0.
    ls_error = 0.
    for i, lam in enumerate(GRID):
        reg = q * lam
        ls = s * projected / (s*s + reg)
        out[i, 0] = np.linalg.norm(ls)
        if check:
            direct = solve(A.T @ A + reg*np.eye(q), A.T @ logits, assume_a="pos")
            ls_error = max(ls_error, np.linalg.norm(direct-Vt.T@ls)/(1+np.linalg.norm(ls)))
        # Coordinates normalize the likelihood and ridge curvature simultaneously.
        scale = np.sqrt(.16*s*s + reg)
        design = U * (s / scale)
        penalty = reg / scale**2
        z = (previous if i else ls) * scale
        for _ in range(35):
            pred = design @ z
            p = expit(pred)
            grad = design.T @ (p-target) + penalty*z
            if np.max(np.abs(grad)) < 1e-11:
                break
            H = (design.T * (p * (1-p))) @ design
            H.flat[::q+1] += penalty
            step = solve(H, grad, assume_a="pos", check_finite=False)
            # For small steps the decrease can fall below floating point precision.
            if np.max(np.abs(design @ step)) <= .25:
                z -= step
                continue
            old = np.sum(np.logaddexp(0, pred) - target*pred) + np.dot(penalty*z, z)/2
            alpha = 1.
            while alpha > 1e-9:
                trial = z-alpha*step
                pred = design @ trial
                new = np.sum(np.logaddexp(0, pred)-target*pred) + np.dot(penalty*trial, trial)/2
                if new <= old - .01*alpha*(grad @ step):
                    break
                alpha /= 2
            z -= alpha*step
        else:
            raise RuntimeError((q, seed, lam, "Newton iteration limit"))
        previous = z / scale
        out[i, 1] = np.linalg.norm(previous)
        # Direct test in original coordinates with the paper's normalization.
        w = Vt.T @ previous
        stationarity = A.T @ (expit(A@w)-target)/q + lam*w
        worst = max(worst, np.linalg.norm(stationarity)/(1+np.linalg.norm(A.T@(target-.5)/q)))
    if np.any(np.diff(out,axis=0) > 1e-6*(1+out[:-1])) or worst >= 1e-7:
        raise RuntimeError((seed, worst, "path check failed"))
    return out, worst, ls_error


def batch(args):
    q, seeds, check = args
    cpu = time.process_time()
    rows, residual, direct = [], 0., 0.
    for seed in seeds:
        values, err, ls = path(q, seed, check)
        rows.append(values)
        residual, direct = max(residual, err), max(direct, ls)
    return np.array(rows), residual, direct, time.process_time()-cpu


def main():
    mode = sys.argv[1]
    assert mode in ("check", "run")
    check = mode == "check"
    OUT.mkdir(exist_ok=True)
    if not check:
        assert json.loads((OUT/"check.json").read_text())["pass"]
    info = {}
    cpu = time.process_time()
    start = time.perf_counter()
    for q in (24, 96):
        rng = np.random.default_rng((441000 if check else 440000)+q)
        n = 4 if check else 2000
        seeds = rng.integers(0, 2**63-1, size=n)
        jobs = [(q, seeds[i:i+20], check) for i in range(0,n,20)]
        if check:
            records = list(map(batch, jobs))
        else:
            with ProcessPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(batch, jobs))
        values = np.concatenate([row[0] for row in records])
        risks = risk(values)
        info[q] = dict(n=n, max_gradient=max(row[1] for row in records),
                       direct_error=max(row[2] for row in records) if check else None,
                       fit_cpu_seconds=sum(row[3] for row in records))
        if check:
            independent = [quad(lambda x: np.sqrt(2/np.pi)*np.exp(-x*x/2)*
                           np.logaddexp(z*x/np.sqrt(2), -z*x/np.sqrt(2)), 0, np.inf,
                           epsabs=1e-11, epsrel=1e-12)[0] for z in values.flat]
            err = np.max(abs(risks.flatten()-independent))
            assert err < 1e-7 and info[q]["direct_error"] < 1e-6
            info[q]["risk_error"] = err
        else:
            with gzip.open(OUT/f"designs_q{q}.csv.gz","wt",newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["seed","lambda","LS_norm","BT_norm","LS_R0","BT_R0"])
                for seed, paths, losses in zip(seeds, values, risks):
                    writer.writerows((seed, lam, *nr, *rr) for lam,nr,rr in zip(GRID,paths,losses))
    info["pass"] = True
    info["wall_seconds"] = time.perf_counter()-start
    info["cpu_seconds"] = time.process_time()-cpu + (0 if check else sum(info[q]["fit_cpu_seconds"] for q in (24,96)))
    (OUT/("check.json" if check else "run.json")).write_text(json.dumps(info,indent=2))

if __name__ == "__main__":
    main()

