"""Corrected single-vote sample-wise sweep (replaces the grid-10 + first-switch bisection of sweep.py).
Same pools, orders, projections and widths as sweep.py; scan.scan checks every prefix until the projected
difference matrix has full column rank d, then bisects, and verifies monotonicity after full rank.
Writes results/sweep_single_fixed.json."""
import time
from multiprocessing import Pool
import numpy as np
from scan import scan
from mt import *
from prereg import pools, order, POOLS
from prereg_amend import ORDERS

_Z = {}


def Z(tag):
    if tag not in _Z:
        _Z[tag] = bases(tag)
    return _Z[tag]


def job(arg):
    pool, o, tag, s, d = arg
    t0 = time.time()
    Pl, _, _ = pools()
    votes = [Pl[pool][i] for i in order(pool, o, len(Pl[pool]), [a//6 for a, _, _ in Pl[pool]])]
    rows = [(a, b) for a, b, _ in votes]
    sg = np.array([2*y-1 for _, _, y in votes])
    A = diff(Z(tag)[s], rows)[:, :d]*sg[:, None]
    r = scan(A, d, verify=True)
    return dict(pool=pool, order=o, tag=tag, seed=s, **r, seconds=round(time.time()-t0, 2))


def main():
    t0 = time.time()
    jobs = [(p, o, t, s, d) for p in POOLS for o in ORDERS for t in TAGS for s in range(len(SEEDS))
            for d in (SWEEP_D if p.endswith('test') else CAL_D)]
    jobs.sort(key=lambda j: (-j[4], -(j[1] >= 100)))
    old = {(r['pool'], r['order'], r['tag'], r['seed'], r['d']): r['m_star'] for r in get('sweep_single.json')['records']}
    out = []
    with Pool(16) as pool:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            r['m_star_old'] = old[r['pool'], r['order'], r['tag'], r['seed'], r['d']]
            out.append(r)
            if i % 100 == 0:
                print('progress', i, len(jobs), round(time.time()-t0), flush=True)
    put('sweep_single_fixed.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%S'), script='sweep_fix.py', records=out))
    ch = [r for r in out if r['m_star'] != r['m_star_old']]
    print('fixed sweep', len(out), 'changed m_star', len(ch), 'nonmonotone', sum(r['nonmonotone'] for r in out),
          'verify violations', sum(len(r.get('verify_violations', [])) for r in out),
          'crosscheck disagreements', sum(len(r['crosscheck_disagree']) for r in out), round(time.time()-t0), 's', flush=True)


if __name__ == '__main__':
    main()
