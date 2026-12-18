"""Sample-wise sweeps. (a) single votes: first number of votes m* at which the zero-ridge estimate
exists at width d (LP not separable). (b) soft labels: held-out CE of the zero-ridge fit as pairs are
added. Usage: python sweep.py single|soft"""
import sys, time
from multiprocessing import Pool
import numpy as np
import heads as P
from separation import fast
from mt import *
from prereg import pools, order, soft_pool, POOLS
from prereg_amend import soft_order, ORDERS

_Z = {}


def Z(tag):
    if tag not in _Z:
        _Z[tag] = bases(tag)
    return _Z[tag]


def single(arg):
    pool, o, tag, s, d = arg
    Pl, _, _ = pools()
    votes = [Pl[pool][i] for i in order(pool, o, len(Pl[pool]), [a//6 for a, _, _ in Pl[pool]])]
    rows = [(a, b) for a, b, _ in votes]
    sg = np.array([2*y-1 for _, _, y in votes])
    A = diff(Z(tag)[s], rows)[:, :d]*sg[:, None]
    M = len(rows)
    grid = list(range(10, M+1, 10)) + ([M] if M % 10 else [])
    sep = [bool(fast(A[:m])) for m in grid]
    if all(sep):
        return dict(pool=pool, order=o, tag=tag, seed=s, d=d, M=M, m_star=None, grid=grid, separable=sep, nonmonotone=False)
    j = sep.index(False)
    lo = grid[j-1] if j else 0; hi = grid[j]
    while hi-lo > 1:                       # first non-separable m inside (lo, hi]
        mid = (lo+hi)//2
        if fast(A[:mid]): lo = mid
        else: hi = mid
    return dict(pool=pool, order=o, tag=tag, seed=s, d=d, M=M, m_star=hi, grid=grid, separable=sep,
                nonmonotone=bool(any(sep[j:])))


def soft(arg):
    o, tag, s, d = arg
    _, qt, qc = pools()
    pairs, ys = soft_pool(qt)
    perm = soft_order(pairs, o)
    rows = [pairs[i] for i in perm]; y = ys[perm]
    er, ey = heldout(qs_included=qc)
    z = Z(tag)[s]
    A = diff(z, rows)[:, :d]; E = diff(z, er)[:, :d]
    ms = np.arange(1, min(len(rows), 4*d)+1)
    risk = np.full(len(ms), np.nan); fails = 0; mg = 0.
    for j, m in enumerate(ms):
        try:
            w, g = P.fit(A[:m], y[:m], 0., 0.)
        except AssertionError:
            fails += 1; continue
        mg = max(mg, g)
        risk[j] = P.ce(E@w, ey).mean()
    return dict(order=o, tag=tag, seed=s, d=d, ms=ms, risk=risk, fit_failures=fails, maxgrad=mg)


def main(kind):
    t0 = time.time()
    if kind == 'single':
        jobs = [(p, o, t, s, d) for p in POOLS for o in ORDERS for t in TAGS for s in range(len(SEEDS))
                for d in (SWEEP_D if p.endswith('test') else CAL_D)]
        jobs.sort(key=lambda j: -j[4])
        fn = single
    else:
        jobs = [(o, t, s, d) for o in ORDERS for t in TAGS for s in range(len(SEEDS)) for d in SWEEP_D]
        jobs.sort(key=lambda j: -j[3])
        fn = soft
    with Pool(16) as pool:
        out = pool.map(fn, jobs, chunksize=1)
    put(f'sweep_{kind}.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%S'), records=out))
    print(kind, len(out), round(time.time()-t0), 's', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
