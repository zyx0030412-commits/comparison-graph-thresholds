"""Independent direct cone intersections on nested Gaussian node designs."""
import argparse
import csv
import json
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.linalg import null_space
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parents[1] / "results"
N = 8000
SEED = 48031


def incidence(n, edges):
    return np.array([np.eye(n)[i] - np.eye(n)[j] for i, j in edges])


def feasible(D, equal=(), strict_all=False):
    """Homogeneity permits sum of nonnegative margins >= 1."""
    constraints = D if strict_all else np.vstack((D, D.sum(axis=0)))
    rhs = -np.ones(len(D)) if strict_all else np.r_[np.zeros(len(D)), -1.]
    eq = np.asarray(equal)
    fit = linprog(np.zeros(D.shape[1]), A_ub=-constraints, b_ub=rhs,
                  A_eq=eq if eq.size else None, b_eq=np.zeros(len(eq)) if eq.size else None,
                  bounds=(None, None), method="highs")
    if fit.status not in (0, 2):
        raise ArithmeticError(fit.message)
    return fit.success


def intersections(matrices):
    """Enumerate possible extreme rays by (d-1)-row cofactors, in batches.

    The input has full column rank; every nonzero feasible pointed polyhedral
    cone has an extreme ray, also when its span is lower dimensional.
    """
    n, m, d = matrices.shape
    hit = np.zeros(n, dtype=bool)
    for rows in combinations(range(m), d-1):
        face = matrices[:, rows, :]
        ray = np.ones((n, d))
        if d > 1:
            for j in range(d):
                ray[:, j] = (-1)**j * np.linalg.det(np.delete(face, j, axis=2))
        size = np.linalg.norm(ray, axis=1)
        live = size > 1e-11
        margins = (matrices @ (ray / np.maximum(size[:, None], 1e-30))[:, :, None])[:, :, 0]
        hit |= live & ((margins.min(axis=1) >= -1e-9) | (margins.max(axis=1) <= 1e-9))
    return hit


TRI = [(0, 1), (1, 2), (2, 0)]
TRI_V = np.array([1/3, 1/2, 1/6])
ZERO_V = np.array([1., 0., 0.])
FAIR_V = .75 * TRI_V + .25 * ZERO_V


def crofton(v):
    q = len(v)-1
    return [2 * sum(v[q-d+1::2]) for d in range(1, q+1)]


def cases():
    forest = [sum(comb(3, j) for j in range(d))/8 for d in range(1, 5)]
    two = TRI + [(a+3, b+3) for a, b in TRI]
    return [
        ("star4_fair", incidence(5, [(0, i) for i in range(1, 5)]), forest),
        ("triangle_fair", incidence(3, TRI), crofton(FAIR_V)),
        ("triangle_ranking", incidence(3, TRI), crofton(TRI_V)),
        ("K4_fair", incidence(4, list(combinations(range(4), 2))), [2/64, 12/64, 40/64]),
        ("two_tri_independent", incidence(6, two), crofton(np.convolve(FAIR_V, FAIR_V))),
        ("two_tri_shared", incidence(6, two), crofton(.75*np.convolve(TRI_V, TRI_V)
                                                    + .25*np.convolve(ZERO_V, ZERO_V))),
        ("triangle_aligned", incidence(3, TRI), [1., 1.]),
    ]


def signs_for(name, B, X, rng):
    if name == "triangle_ranking":
        return np.sign(rng.normal(size=X.shape[:2]) @ B.T)
    if name == "triangle_aligned":
        return np.sign(X[:, :, 0] @ B.T)
    s = rng.choice([-1., 1.], (len(X), len(B)))
    if name == "two_tri_shared":
        s[:, 3:] = s[:, :3]
    return s


def check():
    B = incidence(4, TRI + [(2, 3)])
    known = {}
    for name, D in dict(cycle=B[:3], cycle_bridge=B, dag=B[[0, 1, 3]],
                        rank_def_dag=np.array([[1., 0.], [-1., 0.]])).items():
        known[name] = [feasible(D), feasible(D, strict_all=True)]
    assert list(known.values()) == [[False, False], [True, False], [True, True], [False, False]]
    known["mixed_equalities"] = [feasible(B[3:], equal=B[:3]), feasible(B[:1], equal=B[:1])]
    assert known["mixed_equalities"] == [True, False]
    k4 = cases()[3][1]
    counts = dict(finite=0, quasi=0, full=0)
    for s in product([-1, 1], repeat=6):
        D = np.array(s)[:, None]*k4
        label = "full" if feasible(D, strict_all=True) else "quasi" if feasible(D) else "finite"
        counts[label] += 1
    assert counts == dict(finite=24, quasi=16, full=24)

    rng = np.random.default_rng(3031)
    parity = 0
    for name, B, exact in cases():
        X = rng.normal(size=(16, B.shape[1], len(exact)))
        D = signs_for(name, B, X, rng)[:, :, None]*(B @ X)
        for d in range(1, len(exact)+1):
            observed = intersections(D[:, :, :d])
            expected = [feasible(h) for h in D[:, :, :d]]
            assert np.array_equal(observed, expected)
            parity += len(D)
    return dict(examples=known, K4_enumeration=counts, extreme_ray_LP_comparisons=parity)


def run():
    rows = []
    for i, (name, B, exact) in enumerate(cases()):
        rng = np.random.default_rng(SEED+i)
        X = rng.normal(size=(N, B.shape[1], len(exact)))
        D = signs_for(name, B, X, rng)[:, :, None]*(B @ X)
        prev = np.zeros(N, dtype=bool)
        for d, prob in enumerate(exact, 1):
            hit = intersections(D[:, :, :d])
            assert np.all(~prev | hit)
            prev = hit
            hits = int(hit.sum())
            ci = binomtest(hits, N).proportion_ci(method="wilson")
            rows.append(dict(graph_law=name, seed=SEED+i, d=d, draws=N, hits=hits,
                             mc=hits/N, exact=prob, wilson_lo=ci.low, wilson_hi=ci.high))
    with (OUT/"cones.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    # Section 4's conditional signal extension, in a case where h alone misses C.
    B = incidence(4, [(0, 1), (1, 2), (2, 3)])
    V = np.linalg.svd(B, full_matrices=False)[2].T
    M = B @ V
    h = np.linalg.solve(M, [1., -1., 1.])
    basis = null_space(h[None, :])
    rays = basis.T @ np.linalg.inv(M)
    angles = np.sort(np.arctan2(rays[1], rays[0]) % (2*np.pi))
    aperture = 2*np.pi - np.max(np.diff(np.r_[angles, angles[0]+2*np.pi]))
    assert 0 < aperture < np.pi
    rng = np.random.default_rng(48038)
    D = M @ np.concatenate((np.broadcast_to(h[None, :, None], (N, 3, 1)),
                            rng.normal(size=(N, 3, 2))), axis=2)
    hits = [int(intersections(D[:, :, :d]).sum()) for d in [1,2,3]]
    result = dict(seed=48038, draws=N, teacher_margins=[1,-1,1], hits=hits,
                  exact=[0.,aperture/np.pi,1.], projected_angle_radians=aperture)
    (OUT/"conditional_cone.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    checks = check()
    (OUT/"cones_check.json").write_text(json.dumps(checks, indent=2)+"\n")
    if not args.check:
        run()
