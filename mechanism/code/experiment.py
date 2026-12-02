"""Fit the three mechanism experiments on frozen features."""
import csv
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import null_space
from scipy.special import expit

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE/"frozen_benchmark/code"))
sys.path.insert(0, str(BASE/"rank_free_peaks/code"))
from conditions import array, training
from graph_math import cycles
from design import FAMILIES, GRID, NEW, PROTOCOLS, edges, qr_basis
from evaluate import replicate_peak
from fit import fit, geometry, separation
from outcome import labels
from benchmark import candidate

OUT = BASE/"mechanism/results"
FAMS = ("4C3", "C12", "C3C9")
DRAWS = np.random.default_rng(224240).integers(24, size=(2000, 24))


def save(name, rows):
    compressed = name in ("A","C")
    path = OUT / (name + (".csv.gz" if compressed else ".csv"))
    opener = gzip.open if compressed else open
    with opener(path.with_suffix(".part"), "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".part").replace(path)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def rank(fam):
    return 24 * (12 - len(FAMILIES[fam]))


def data(block, seed, fam, view, cal=False, block_projection=None):
    idx = np.arange(24) + (0 if cal else 96 + 24 * block)
    t = array("eval_teacher.npy")
    if block_projection is None:
        A, aa, bb = training(view, seed, idx, fam)
        Z = array(f"{view}_{seed}_eval.npy")[idx]
    else:
        # The training store is eval[:288, :12] in the archived design.py.
        assert (block, seed, view, cal) == (0, 0, "raw", False)
        Z = np.load(block_projection, allow_pickle=False)
        assert Z.shape == (24, 16, max(GRID)) and Z.dtype == np.float64
        a, b = edges(fam)
        order = array("order.npy")[seed, idx]
        aa, bb = order[:,a], order[:,b]
        i = np.arange(len(idx))[:,None]
        A = (Z[i,aa] - Z[i,bb]).reshape(-1, Z.shape[-1])
    ys = labels(seed, idx, t, aa, bb)
    test, truth = pairs(Z, t[idx])
    return idx, A, aa, bb, ys, test, truth


def pairs(Z, t):
    a, b = NEW.T
    return Z[:, a] - Z[:, b], expit(t[:, a] - t[:, b])


def solve(g, y):
    w, obj, _, c = fit(g, y, tol=1e-9)
    w, obj2, grad, _ = fit(g, y, tol=1e-10, limit=160, start=c)
    assert abs(obj-obj2) < 1e-7 and grad < 1e-7 and np.isfinite(w).all()
    return w


def risk(test, truth, w):
    z = test[:, :, :len(w)] @ w
    return (np.logaddexp(0., z) - truth*z).mean(axis=1)


def peak(risks, q, secondary=True):
    s, j, sides, means, lows = candidate(risks, DRAWS)
    assert s != "unavailable"
    row = dict(peak=GRID[j] if s == "peak" else None, status=s, candidate=GRID[j])
    for i, side in enumerate(("left", "right")):
        row[side] = GRID[sides[i]] if sides else None
        row[side + "_gain"] = means[i] if sides else None
        row[side + "_lower"] = lows[i] if sides else None
    if secondary:
        row["q_window_peak"] = replicate_peak(risks, q)[1]
    return row


@lru_cache(None)
def graph_basis(fam):
    return geometry(cycles(FAMILIES[fam]))


def node_opt(fam, y):
    # The minimum-norm solution in node coordinates has each component centered.
    return np.stack([solve(graph_basis(fam), yy) for yy in y.reshape(-1, 12)])


def fits(block, seed, fam, kind, block_projection=None):
    view = "raw_signal" if kind == "B" else "raw"
    idx, A, aa, _, ys, test, truth = data(block, seed, fam, view, block_projection=block_projection)
    q = rank(fam)
    conditions = [(p, ys[p]) for p in ("oracle", "smooth")] if kind == "B" else [
        (alpha, (1-alpha)*ys["smooth"] + alpha*.8) for alpha in (0., .25, .5, .75, 1.)]
    if kind == "check":
        conditions = [conditions[0]]
    scores, norms = [], []
    for d in GRID:
        g = geometry(A[:, :d])
        assert len(g[1]) == min(d, q)
        ws = [solve(g, y) for _, y in conditions]
        scores.append([risk(test, truth, w) for w in ws])
        norms.append([np.linalg.norm(w) for w in ws])
    scores, norms = np.array(scores), np.array(norms)
    rows = []
    for i, (condition, y) in enumerate(conditions):
        R = scores[:, i]
        if kind in ("check", "B"):
            tag = condition if kind == "B" else "smooth"
            with np.load(f"data/heldout_fits/b24_{block}_{seed}_{fam}_{view}.npz") as arch:
                ref = arch["same_new"][PROTOCOLS.index(tag), 0]
            np.testing.assert_allclose(R, ref, atol=1e-7, rtol=1e-6)
            err = float(abs(R-ref).max())
        classification = peak(R, q)
        base = dict(family=fam, block=block, seed=seed, q=q, **classification)
        if kind == "check":
            assert classification["peak"] == q
            rows.append(dict(**base, max_abs_error=err, widths=len(GRID), prompts=24))
            continue
        nodes = node_opt(fam, y)
        base["a_norm"] = np.linalg.norm(nodes)
        if kind == "A":
            base["alpha"] = condition
        else:
            t = array("eval_teacher.npy")[idx[:, None], aa].copy()
            j = 0
            for length in FAMILIES[fam]:
                comp = t[:, j:j+length]
                comp -= comp.mean(axis=1, keepdims=True)
                j += length
            h = t.ravel()/np.linalg.norm(t)
            base.update(label=condition, b_norm=np.linalg.norm(nodes.ravel()-h*(h@nodes.ravel())),
                        archive_max_abs_error=err)
        rows.extend(dict(**base, d=d, loss=R[j].mean(), head_norm=norms[j,i])
                    for j,d in enumerate(GRID))
    return rows


def mixed(A, y):
    # Work in edge-logit coordinates; remove equality-constrained directions.
    U = geometry(A)[0]
    boundary = (y == 0) | (y == 1)
    if not boundary.any():
        return False
    E = U[~boundary]
    if not len(E):
        return separation(U, y) != "finite"
    N = null_space(E, rcond=1e-11)
    if not N.shape[1]:
        return False
    K = U[boundary] @ N
    K[np.abs(K) < 1e-12] = 0.
    return separation(K, y[boundary]) != "finite"


@lru_cache(None)




@lru_cache(None)
def frozen(cal=False):
    ids = np.arange(24) + (0 if cal else 96)
    files = sorted(Path("data/rollouts").glob("*.npy"))
    assert len(files) == 384
    with np.load("data/design/transform.npz") as f:
        return (np.stack([np.load(files[i]) for i in ids]).astype(float)-f["center"])/f["scale"]


def project(X, seed):
    # Identical QR and column signs as design.qr_basis(raw); T is identity.
    M = np.random.default_rng(seed).normal(size=(896,max(GRID)))
    Q,R = np.linalg.qr(M,mode="reduced")
    return X @ (Q*np.sign(np.diag(R)))


@lru_cache(None)
def fixed_case(fam):
    idx, _, aa, bb, ys, _, _ = data(0,0,fam,"raw")
    return np.arange(24)[:,None], aa, bb, ys["smooth"], array("eval_teacher.npy")[idx]


def c_one(seed, fam):
    Z = project(frozen(), seed)
    ix,aa,bb,y,t = fixed_case(fam)
    A = (Z[ix,aa]-Z[ix,bb]).reshape(288,-1)
    test,p = pairs(Z,t)
    q = rank(fam)
    rows = []
    for d in (q-16,q,q+16):
        g = geometry(A[:,:d])
        assert len(g[1]) == min(q,d)
        w = solve(g,y)
        rows.append(dict(block=0,label_seed=0,projection_seed=seed,family=fam,q=q,d=d,
                         loss=risk(test,p,w).mean(),null_loss=risk(test,.5,w).mean(),
                         head_norm=np.linalg.norm(w),smin=g[1][-1]))
    return rows


def dev():
    idx,A,aa,bb,ys,test,p = data(0,0,"4C3","raw",True)
    Z = project(frozen(True),67100)
    np.testing.assert_allclose(Z,array("raw_0_eval.npy")[idx],rtol=1e-10,atol=1e-10)
    t = array("eval_teacher.npy")[idx]
    Zs = array("raw_signal_0_eval.npy")[idx,:,0]
    np.testing.assert_allclose(t,Zs*(np.vdot(t,Zs)/np.vdot(Zs,Zs)),atol=1e-10)
    n = node_opt("4C3",ys["oracle"])
    tr = t[np.arange(24)[:,None],aa].reshape(24,4,3)
    np.testing.assert_allclose(n.reshape(tr.shape),tr-tr.mean(2,keepdims=True),atol=1e-6)
    assert np.linalg.norm(node_opt("C12",np.full(288,.8))) < 1e-10
    for d in (64,160,191,192):
        g = geometry(A[:,:d])
        assert mixed(A[:,:d],ys["raw8"]) == (separation(g[0],ys["raw8"]) != "finite")
    # Known cone examples including an equality leaving only the design kernel.
    assert mixed(np.eye(3), np.array([.5,1.,0.]))
    assert not mixed(np.ones((3,1)),np.array([.5,1.,0.]))


def job(task):
    k, args = task
    if k == "C":
        return c_one(*args)
    return fits(*args,k)


def main(mode):
    if mode == "A-trajectory":
        rows = fits(0, 0, "4C3", "A", Path("data/design/raw_0_block0.npy"))
        save("A_trajectory", rows)
        print("4C3, block 0, seed 0:", len(rows), "rows (5 mixtures x 20 widths)")
        return
    if mode == "check":
        dev()
        records = [row for b in (3,0) for f in FAMS[:2] for row in fits(b,1,f,"check")]
        write_json(OUT/"check.json",dict(passed=True,calibration=True,reproduction=records))
        print("Reproduction passed",flush=True)
        return
    assert json.loads((OUT/"check.json").read_text())["passed"]
    tasks = [(mode,(b,s,f)) for f in (FAMS[:2] if mode=="A" else FAMS)
             for b in range(8) for s in range(3)]
    if mode == "C":
        tasks = [(mode,(start+i,f)) for f,start in zip(FAMS,(410000,420000)) for i in range(512)]
    rows = []
    with ProcessPoolExecutor(8) as pool:
        for j, subset in enumerate(pool.map(job,tasks,chunksize=2),1):
            rows.extend(subset)
            if j % (100 if mode=="C" else 24)==0:
                print(mode,j,len(tasks),flush=True)
    save(mode,rows)


if __name__ == "__main__":
    os.chdir(BASE/"frozen_benchmark")
    main(sys.argv[1])
