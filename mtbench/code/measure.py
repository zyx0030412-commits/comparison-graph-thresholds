"""Measurements on block designs: exact separability width T (LP) per projection seed, and held-out
CE curves at three ridges. Usage: python measure.py B5|B10 cal|test"""
import sys, time
from multiprocessing import Pool
import numpy as np
import heads as P
from separation import onset, lp, development_check, encode_t
from mt import *

_Z = {}


def Z(tag):
    if tag not in _Z:
        _Z[tag] = bases(tag)
    return _Z[tag]


def dev_check(a, t, limit):
    """separation.development_check, tolerant of HiGHS 'unknown status' in the independent LP (counted)."""
    from separation import independent_lp
    ds = sorted(set([1, limit, *[int(k) for k in (t-1, t) if 1 <= k <= limit]]))
    unknown = 0
    for d in ds:
        x = a[:, :d]
        r1 = robust_lp(x); r2 = fast(x)
        try:
            r3 = bool(independent_lp(x))
        except ArithmeticError:
            r3 = r1; unknown += 1
        assert r1 == r2 == r3 == (d >= t), (d, t, r1, r2, r3)
    return dict(widths=len(ds), independent_unknown=unknown)


def job(arg):
    panel, b, di, tag, check = arg
    name, typ, rows, y = designs(panel, b)[di]
    qs = set(blocks()[panel]['blocks'][b])
    er, ey = heldout(qs_excluded=qs)
    X = features(tag)
    rank = feature_rank(X, rows)
    q = rank_q(rows)[0]
    lim = min(rank, NCOL)
    grid = grid_for(q)
    sg = 2*y-1
    LP_FALLBACKS.clear(); checks = []
    Ts = []; risks = np.full((len(LAM), len(SEEDS), len(grid)), np.nan); fails = 0; maxgrad = 0.
    for s, z in enumerate(Z(tag)):
        a = diff(z, rows); e = diff(z, er)
        signed = a*sg[:, None]
        t = onset(signed, lim, robust_lp)
        if check and s == 0:
            checks.append(dev_check(signed, t, lim))
        Ts.append(encode_t(t))
        for j, d in enumerate(grid):
            geom = P.geometry(a[:, :d])
            for k, lam in enumerate(LAM):
                try:
                    w, g = P.fit(a[:, :d], y, 0., lam, geom)
                except AssertionError:
                    fails += 1; continue
                maxgrad = max(maxgrad, g)
                risks[k, s, j] = P.ce(e[:, :d]@w, ey).mean()
    mean = risks.mean(axis=1)
    return dict(panel=panel, block=b, design=name, type=typ, tag=tag, m=len(rows), q=q, rank=rank, limit=lim,
                T=Ts, grid=grid, curves=risks, peaks=[peak(c, grid) for c in mean],
                seedpeaks=[[peak(c, grid) for c in rr] for rr in risks], fit_failures=fails, maxgrad=maxgrad,
                heldout_votes=len(er), lp_fallbacks=list(LP_FALLBACKS), dev_checks=checks)


def main(panel, part):
    t0 = time.time()
    bl = blocks()[panel]
    jobs = []
    for b in bl[part]:
        for di in range(len(designs(panel, b))):
            for tag in TAGS:
                jobs.append((panel, b, di, tag, part == 'cal' and di in (0, 5, 6)))
    jobs.sort(key=lambda j: -len(designs(j[0], j[1])[j[2]][2]))
    with Pool(16) as pool:
        out = pool.map(job, jobs, chunksize=1)
    put(f'measure_{panel}_{part}.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%S'), records=out))
    print(panel, part, len(out), 'records', round(time.time()-t0), 's; fit failures', sum(r['fit_failures'] for r in out),
          'maxgrad', max(r['maxgrad'] for r in out), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
