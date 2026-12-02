"""Separability-width forecast with the real feature geometry (Corollary 5).

For the rating-to-human designs, the original forecast assumed isotropic Gaussian features.  With
X_d = F Q_d (nested Haar projections of fixed features F), the separability event at width d is
col(B F Q_d) meeting the order cone; this script estimates its distribution by Monte Carlo, drawing
votes from the same design-independent vote model as the original forecast (Bradley--Terry votes on
independent Gaussian node utilities with variance 1/2) and testing recession by linear programming.
No training or test labels are read.

Usage: python anisotropy.py <multipref_directory> <feature_dir> <out_json>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit

multipref = Path(sys.argv[1])
FEAT = Path(sys.argv[2])
OUT = Path(sys.argv[3])
GRID = np.array([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 32, 40, 48])
DRAWS = 200


def blocks(split):
    ids = [x["index"] for x in json.loads((multipref / "results/splits.json").read_text()) if x["split"] == split]
    return np.array(ids).reshape(-1, 8)


def block_edges(ids, seed, family):
    edges = []
    for k, i in enumerate(ids):
        perm = np.random.default_rng([37210, seed, int(i)]).permutation(4)
        if family == "high":
            motif = [(0, 1), (1, 2), (2, 3)]
        elif k % 2:
            motif = [(0, 1), (1, 2), (2, 3), (3, 0)]
        else:
            motif = [(0, 1), (2, 3)]
        for a, b in motif:
            a, b = sorted((int(perm[a]), int(perm[b])))
            edges.append((int(i), a, b))
    return edges


def projected(model, seed):
    f = np.load(FEAT / f"features_{model}.npz")
    X = f["X"].astype(float)
    ptr = f["ptr"]
    cal = np.concatenate([X[ptr[i]:ptr[i + 1]] for i in blocks("caltrain").ravel()])
    center = cal.mean(0)
    scale = np.sqrt(np.mean((cal - center) ** 2))
    z = np.random.default_rng(67100 + seed).normal(size=(X.shape[1], max(GRID)))
    Q, T = np.linalg.qr(z, mode="reduced")
    basis = Q * np.sign(np.diag(T))
    return (X - center) @ basis / scale, ptr


def incidence(edges):
    ids = list(dict.fromkeys(i for i, a, b in edges))
    B = np.zeros((len(edges), 4 * len(ids)))
    for j, (i, a, b) in enumerate(edges):
        B[j, 4 * ids.index(i) + a] = 1
        B[j, 4 * ids.index(i) + b] = -1
    return B


def recession(D):
    """True if some v has D v >= 0 and D v != 0 (hard votes on every row)."""
    C = np.column_stack((D, -D))
    res = linprog(-C.sum(axis=0), A_ub=np.vstack((-C, np.ones(C.shape[1]))),
                  b_ub=np.r_[np.zeros(len(C)), 1.0], bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return -res.fun > 1e-8


def first_width(A, sigma):
    D = sigma[:, None] * A
    lo, hi = 0, len(GRID) - 1
    if not recession(D[:, :GRID[hi]]):
        return np.inf
    while lo < hi:  # nested widths: recession is monotone in d
        mid = (lo + hi) // 2
        if recession(D[:, :GRID[mid]]):
            hi = mid
        else:
            lo = mid + 1
    return GRID[lo]


def lower_median(x):
    x = np.sort(np.asarray(x, float))
    return x[(len(x) - 1) // 2]


def main():
    rng = np.random.default_rng(20261126)
    out = {"draws_per_design": DRAWS, "grid": GRID.tolist(), "results": {}}
    for model in ["05", "15"]:
        for family in ["low", "high"]:
            aniso, iso = [], []
            for s in range(3):
                Z, ptr = projected(model, s)
                for ids in blocks("heldout"):
                    edges = block_edges(ids, s, family)
                    B = incidence(edges)
                    A = np.array([Z[ptr[i] + a] - Z[ptr[i] + b] for i, a, b in edges])
                    for _ in range(DRAWS):
                        util = rng.normal(0, 2 ** -0.5, size=B.shape[1])
                        sigma = np.where(rng.random(len(B)) < expit(B @ util), 1.0, -1.0)
                        aniso.append(first_width(A, sigma))
                        G = rng.normal(size=(B.shape[1], max(GRID)))  # isotropic control
                        iso.append(first_width(B @ G, sigma))
            out["results"][f"{model}_{family}"] = {
                "aniso_median": float(lower_median(aniso)),
                "iso_median": float(lower_median(iso)),
                "aniso_cdf": {int(d): float(np.mean(np.array(aniso) <= d)) for d in GRID},
                "iso_cdf": {int(d): float(np.mean(np.array(iso) <= d)) for d in GRID},
                "n": len(aniso),
            }
            print(model, family, out["results"][f"{model}_{family}"]["aniso_median"],
                  out["results"][f"{model}_{family}"]["iso_median"], flush=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
