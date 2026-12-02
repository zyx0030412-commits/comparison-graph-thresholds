"""Gaussian BT risk quantiles on nested widths, using only CPU."""
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from scipy.stats import kstest

WS = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(WS.parent / "frozen_benchmark" / "code"))
from fit import fit, geometry

N_DESIGNS = 4096
N_TEST = 256
WIDTHS = np.arange(1, 65)
FAMILIES = {"4C3": (3, 3, 3, 3), "C12": (12,)}
CONDITIONS = ("independent", "k8", "k32", "oracle_k8", "oracle_k32")
QUANTILES = (.5, .75, .9)


def incidence(cycles):
    following = np.concatenate([
        np.roll(np.arange(start, start + size), -1)
        for start, size in zip(np.cumsum((0, *cycles[:-1])), cycles)
    ])
    following = (following + 12 * np.arange(4)[:, None]).ravel()
    return np.eye(48) - np.eye(48)[following]


def graph_logits(y, cycles):
    """On each cycle, sigma(z)-y is constant and the logits sum to zero."""
    out = np.empty_like(y)
    start = 0
    for size in cycles * 4:
        sl = slice(start, start + size)
        p = y[:, sl]
        lo = -p.min(axis=1, keepdims=True)
        hi = 1 - p.max(axis=1, keepdims=True)
        for _ in range(53):
            mid = (lo + hi) / 2
            safe = np.clip(p + mid, 1e-16, 1 - 1e-16)
            positive = logit(safe).sum(axis=1, keepdims=True) > 0
            lo = np.where(positive, lo, mid)
            hi = np.where(positive, mid, hi)
        out[:, sl] = logit(p + (lo + hi) / 2)
        start += size
    return out


def restricted_logits(u, y):
    """Batched Newton solves in orthonormal logit coordinates."""
    ut = u.swapaxes(-2, -1)
    z = np.zeros((*y.shape, 1))
    for _ in range(60):
        p = expit(z)
        gradient = ut @ (p - y[..., None])
        if np.abs(gradient).max() < 3e-10:
            return ut @ z
        hessian = ut @ (p * expit(-z) * u)
        dz = u @ np.linalg.solve(hessian, gradient)
        previous = (np.logaddexp(0, z[..., 0]) - y * z[..., 0]).sum(axis=1)
        candidate = z - dz
        for _ in range(25):
            next_loss = (
                np.logaddexp(0, candidate[..., 0]) - y * candidate[..., 0]
            ).sum(axis=1)
            reduced = next_loss <= previous + 1e-12
            if reduced.all():
                break
            candidate[~reduced] = (candidate[~reduced] + z[~reduced]) / 2
        else:
            raise ArithmeticError("BT Newton line search failed")
        z = candidate
    raise ArithmeticError("BT Newton gradient tolerance failed")


def population_null(norm):
    nodes, weights = np.polynomial.legendre.leggauss(48)
    small = norm < 1
    r = norm[:, None]
    result = norm / np.sqrt(np.pi)
    t = 8 * (nodes + 1)
    result[small] += (
        np.logaddexp(0, -r[small] * t) * np.exp(-t ** 2 / 4)
        @ (8 * weights / np.sqrt(np.pi))
    )
    t = 18 * (nodes + 1)
    result[~small] += (
        np.exp(-(t / r[~small]) ** 2 / 4) * np.logaddexp(0, -t)
        @ (18 * weights / np.sqrt(np.pi))
    ) / norm[~small]
    return result


def batch(x, external, votes, x_test, external_test, cycles, directions, check=False):
    b = incidence(cycles)
    u, s, vt = geometry(b)
    v = vt.T
    q = len(s)
    clean_logits = [external[:, None, :] @ b.T]
    clean_logits += [(x @ teacher)[:, None, :] @ b.T for teacher in directions]
    clean = expit(np.concatenate(clean_logits, axis=1))
    targets = np.concatenate((.2 + .6 * (votes[:, None, :] < clean), clean[:, 1:]), axis=1)
    clean_test = expit(np.stack(
        [external_test, *(x_test @ teacher for teacher in directions),
         *(x_test @ teacher for teacher in directions)], axis=1
    ))
    a = np.stack([graph_logits(y, cycles) @ (u / s) for y in targets.transpose(1, 0, 2)], axis=-1)
    assert np.max(np.abs((expit((u * s) @ a) - targets.transpose(0, 2, 1)).transpose(0, 2, 1) @ u)) < 1e-9
    g = v.T @ x
    design = b @ x
    risks = np.empty((len(x), len(WIDTHS), len(CONDITIONS), 2))
    pivots = np.empty((len(x), 3))
    checked = []
    for j, d in enumerate(WIDTHS):
        if d < q:
            frame, r = np.linalg.qr(design[:, :, :d])
            w = np.empty((len(x), d, len(CONDITIONS)))
            for i, y in enumerate(targets.transpose(1, 0, 2)):
                if i >= 3 and d >= (8, 32)[i - 3]:
                    w[:, :, i] = directions[i - 3][:d]
                else:
                    w[:, :, i] = np.linalg.solve(r, restricted_logits(frame, y))[..., 0]
        else:
            frame, r = np.linalg.qr(g[:, :, :d].swapaxes(-2, -1))
            w = frame @ np.linalg.solve(r.swapaxes(-2, -1), a)
        norm = np.linalg.norm(w, axis=1)
        risk_null = population_null(norm.ravel()).reshape(norm.shape)
        ztest = (x_test[:, :, :d] @ w).transpose(0, 2, 1)
        # Use the two softplus terms to avoid subtraction of very large logits.
        risk_clean = (
            clean_test * np.logaddexp(0, -ztest) + (1 - clean_test) * np.logaddexp(0, ztest)
        ).mean(axis=-1)
        risks[:, j, :, 0] = risk_null
        risks[:, j, :, 1] = risk_clean
        if q <= d <= q + 2:
            pivots[:, d - q] = np.sum(a[:, :, 0] ** 2, axis=1) / norm[:, 0] ** 2
        if check and d in (q - 2, q - 1, q, q + 1, q + 8):
            for i, y in enumerate(targets[0]):
                reference, *_ = fit(geometry(design[0, :, :d]), y, tol=1e-9)
                error = np.linalg.norm(w[0, :, i] - reference) / max(1., np.linalg.norm(reference))
                assert error < 2e-7, (cycles, d, i, error)
                checked.append(error)
    assert np.isfinite(risks).all()
    return risks, pivots, checked


def inputs(rng, size):
    x = rng.normal(size=(size, 48, len(WIDTHS)))
    external = rng.normal(size=(size, 48))
    votes = rng.random(size=(size, 48))
    x_test = np.sqrt(2) * rng.normal(size=(size, N_TEST, len(WIDTHS)))
    external_test = np.sqrt(2) * rng.normal(size=(size, N_TEST))
    return x, external, votes, x_test, external_test


def main():
    sign = np.random.default_rng(20261122).choice([-1., 1.], 32)
    directions = [np.r_[sign[:k] / np.sqrt(k), np.zeros(len(WIDTHS) - k)] for k in (8, 32)]
    check_rng = np.random.default_rng([22003, 1])
    checks = {}
    for family, cycles in FAMILIES.items():
        _, _, errors = batch(*inputs(check_rng, 3), cycles, directions, check=True)
        checks[family] = {"benchmark_relative_norm_error_max": max(errors)}
    print("Gaussian benchmark parity passed", checks, flush=True)
    rng = np.random.default_rng(22003)
    results = {family: [] for family in FAMILIES}
    pivot_samples = {family: [] for family in FAMILIES}
    for first in range(0, N_DESIGNS, 64):
        data = inputs(rng, min(N_DESIGNS - first, 64))
        for family, cycles in FAMILIES.items():
            risk, statistic, _ = batch(*data, cycles, directions)
            results[family].append(risk)
            pivot_samples[family].append(statistic)
        if (first + 64) % 512 == 0:
            print(f"{first + 64}/{N_DESIGNS} designs", flush=True)
    results = {family: np.concatenate(risk) for family, risk in results.items()}
    checks.update({
        family: {**checks[family], "pivot_ks_D_df_1_2_3": [
            float(kstest(statistic[:, col], "chi2", args=(col + 1,)).statistic)
            for col in range(3)
        ]}
        for family, samples in pivot_samples.items()
        for statistic in [np.concatenate(samples)]
    })
    assert max(max(check["pivot_ks_D_df_1_2_3"]) for check in checks.values()) < .04
    np.savez_compressed(WS / "results" / "gaussian_risks.npz", widths=WIDTHS, conditions=CONDITIONS, **results)
    summaries = {
        family: {
            condition: {
                label: {
                    str(p): {"peak_d": int(WIDTHS[np.argmax(values)]), "values": values.tolist()}
                    for p, values in zip(QUANTILES, np.quantile(risk[:, :, i, m], QUANTILES, axis=0))
                }
                for m, label in enumerate(("null", "clean"))
            }
            for i, condition in enumerate(CONDITIONS)
        }
        for family, risk in results.items()
    }
    (WS / "results" / "gaussian.json").write_text(json.dumps(
        {"additional": True, "designs": N_DESIGNS, "held_out_pairs": N_TEST, "seed": 22003,
         "widths": WIDTHS.tolist(), "checks": checks, "summaries": summaries}, indent=2
    ))


if __name__ == "__main__":
    main()
