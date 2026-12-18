"""Check graphs.face_pmf and graphs.graph(cone=True) on small graphs with conflicting arcs
and directed cycles against (i) an exact active-set projection and (ii) a brute-force Monte Carlo
of the separability width T with Gaussian node features and the LP of separation.py."""
import itertools, json, sys
from pathlib import Path
import numpy as np
from graphs import face_pmf, graph
from separation import onset, lp

W = Path(__file__).resolve().parents[1]


def exact_face_dim(B, z, q):
    """Projection of z onto {v: Bv>=0} by enumerating active sets (KKT); returns face dim."""
    m = len(B)
    for k in range(m+1):
        for S in itertools.combinations(range(m), k):
            S = list(S)
            if S:
                BS = B[S]
                # v = z - BS^T mu, BS v = 0 -> mu = lstsq(BS BS^T, BS z)
                mu = np.linalg.lstsq(BS @ BS.T, BS @ z, rcond=None)[0]
                v = z - BS.T @ mu
                lam = -mu  # v = z + BS^T lam with lam >= 0
                if np.min(lam) < -1e-9:
                    continue
            else:
                v = z
            if np.min(B @ v) < -1e-9:
                continue
            tight = B[np.abs(B @ v) < 1e-8]
            return q - (np.linalg.matrix_rank(tight) if len(tight) else 0)
    raise RuntimeError


def canon(n, arcs):
    return tuple(sorted(set(arcs)))


CASES = {
    'edge': (2, [(0, 1)]),
    'conflict_pair': (2, [(0, 1), (1, 0)]),
    'ordered_triangle': (3, [(0, 1), (1, 2), (0, 2)]),
    'cyclic_triangle': (3, [(0, 1), (1, 2), (2, 0)]),
    'path_with_conflict': (3, [(0, 1), (1, 0), (1, 2)]),
    'triangle_with_conflict': (3, [(0, 1), (1, 0), (1, 2), (0, 2)]),
    'cycle_plus_pendant': (4, [(0, 1), (1, 2), (2, 0), (2, 3)]),
    'directed_4cycle': (4, [(0, 1), (1, 2), (2, 3), (3, 0)]),
    'K4_one_cycle': (4, [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]),
    'K4_transitive': (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]),
    'K4_conflicts': (4, [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (0, 3)]),
    'five_mixed': (5, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 3), (0, 4), (1, 3)]),
    'five_two_cycles': (5, [(0, 1), (1, 0), (2, 3), (3, 4), (4, 2), (0, 2), (1, 4)]),
    'six_mtbench_like': (6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (3, 5), (0, 3), (5, 1), (2, 4), (4, 2)]),
}
KNOWN = {'edge': [.5, .5], 'conflict_pair': [1, 0], 'ordered_triangle': [1/3, 1/2, 1/6],
         'cyclic_triangle': [1, 0, 0], 'path_with_conflict': [.5, .5, 0], 'triangle_with_conflict': [.5, .5, 0],
         'cycle_plus_pendant': [.5, .5, 0, 0], 'directed_4cycle': [1, 0, 0, 0]}


def main():
    rng = np.random.default_rng(54101)
    out = {}
    worst_pmf = 0.; worst_ks = 0.
    for name, (n, arcs) in CASES.items():
        q = n-1
        pmf = face_pmf(n, canon(n, arcs))
        B = np.zeros((len(set(arcs)), n))
        for j, (a, b) in enumerate(sorted(set(arcs))):
            B[j, a] = 1; B[j, b] = -1
        dims = [exact_face_dim(B, z, q) for z in rng.normal(size=(4000, n))]
        ex = np.bincount(dims, minlength=n)/len(dims)
        se = np.sqrt(np.maximum(ex*(1-ex), 1/4000)/4000) + np.sqrt(np.maximum(pmf*(1-pmf), 1/4096)/4096)
        z_pmf = float(np.max(np.abs(ex-pmf)/se))
        # brute-force T distribution: Gaussian features, nested widths 1..q, three disjoint copies
        copies = 3
        E = [(a+c*n, b+c*n) for c in range(copies) for a, b in arcs]
        Q, _, _, h = graph(E, True)
        cdf_th = _cdf(E)
        Bm = np.zeros((len(E), n*copies))
        for j, (a, b) in enumerate(E):
            Bm[j, a] = 1; Bm[j, b] = -1
        Ts = []
        for r in range(1500):
            X = rng.normal(size=(n*copies, Q))
            Ts.append(onset(Bm @ X, Q, lp))
        Ts = np.array(Ts)
        cdf_mc = np.array([np.mean(Ts <= d) for d in range(1, Q+1)])
        ks = float(np.max(np.abs(cdf_mc-cdf_th)))
        worst_ks = max(worst_ks, ks)
        rec = dict(n=n, arcs=arcs, face_pmf=pmf.tolist(), exact_projection_mc=ex.tolist(), max_z=z_pmf,
                   T_copies=copies, q=Q, iso_median=h, T_mc_median=float(np.median(Ts)) if np.isfinite(np.median(Ts)) else None,
                   cdf_theorem=cdf_th.tolist(), cdf_mc=cdf_mc.tolist(), ks=ks)
        if name in KNOWN:
            rec['known'] = KNOWN[name]
            rec['known_maxdiff'] = float(np.max(np.abs(np.array(KNOWN[name])-pmf)))
        out[name] = rec
        worst_pmf = max(worst_pmf, z_pmf)
        print(name, 'pmf', np.round(pmf, 3), 'exact', np.round(ex, 3), 'z', round(z_pmf, 2), 'KS', round(ks, 3), 'iso', h, flush=True)
    out['summary'] = dict(max_z_pmf=worst_pmf, max_ks=worst_ks,
                          max_known_diff=max(r.get('known_maxdiff', 0) for r in out.values() if isinstance(r, dict) and 'n' in r))
    (W/'results/check_cone.json').write_text(json.dumps(out, indent=1))
    print(out['summary'])


def _cdf(E):
    """Pr(T<=d), d=1..q, recomputed from graph()'s internals (joint PMF)."""
    from collections import Counter, defaultdict
    from graphs import components
    B, lab, q = components(E)
    by = defaultdict(set)
    for a, b in E:
        by[lab[a]].add((a, b))
    joint = np.ones(1)
    for arcs in by.values():
        ind = Counter(b for a, b in arcs); out = Counter(a for a, b in arcs)
        ns = sorted({v for a in arcs for v in a}, key=lambda v: (ind[v], out[v], v))
        ix = {v: j for j, v in enumerate(ns)}
        joint = np.convolve(joint, face_pmf(len(ns), tuple(sorted((ix[a], ix[b]) for a, b in arcs))))
    cdf = np.array([2*joint[q-d+1::2].sum() for d in range(1, q+1)])
    if q and joint[0] < 1-1e-14:
        cdf[-1] = 1.
    return np.clip(cdf, 0, 1)


if __name__ == '__main__':
    main()
