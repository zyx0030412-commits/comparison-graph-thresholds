"""Grouped orders were added after the initial forecasts and before any measurement.
Reason: under uniformly random orders, q(m) = m for most m <= 128 (pairs land in new (question, turn)
groups), so the soft-label sweep cannot separate the Theorem-1 rule q(m) = d from the count rule m = d.
Added: a question-clustered order family (orders 100-109) for both sweeps; forecasts below. Count rules in
the single-vote sweep are calibrated per order family on the calibration pools (and, as a secondary
report, pooled over both families). Writes results/prereg_amendment.json."""
from datetime import datetime, timezone
from multiprocessing import Pool
import numpy as np
from mt import *
import prereg as PR

ORDERS = list(range(NORDER)) + list(range(100, 100+NORDER))


def soft_order(pairs, o):
    if o < 100:
        return np.random.default_rng([54007, o]).permutation(len(pairs))
    rng = np.random.default_rng([54009, o])
    g = np.array([a//6 for a, _ in pairs])
    ids = rng.permutation(np.unique(g))
    return np.concatenate([rng.permutation(np.flatnonzero(g == k)) for k in ids])


def init():
    load_pmf()


def main():
    jobs = [(p, o) for p in PR.POOLS for o in range(100, 100+NORDER)]
    with Pool(16, initializer=init) as pool:
        keys = set().union(*pool.map(PR.sweep_keys, jobs))
        print('new classes', ensure_pmf(keys, pool), flush=True)
    with Pool(16, initializer=init) as pool:
        sw = pool.map(PR.sweep_iso, jobs, chunksize=1)
    _, qt, _ = PR.pools()
    pairs, _ = PR.soft_pool(qt)
    soft = []
    for o in range(100, 100+NORDER):
        perm = soft_order(pairs, o)
        Q = np.array([rank_q([pairs[i] for i in perm[:m]])[0] for m in range(1, len(pairs)+1)])
        soft.append(dict(order=o, q=Q, m_q={d: int(np.argmax(Q >= d))+1 for d in SWEEP_D}, m_count={d: d for d in SWEEP_D}))
    # Check that adding grouped orders leaves the random-order forecasts unchanged.
    old = get('prereg.json')
    chk = PR.sweep_iso(('human_test', 0)); ref = [r for r in old['sweep_single'] if r['pool'] == 'human_test' and r['order'] == 0][0]
    assert np.array_equal(np.asarray(chk['T_iso'], float), np.asarray(ref['T_iso'], float))
    assert np.array_equal(soft_order(pairs, 0), np.random.default_rng([54007, 0]).permutation(len(pairs)))
    put('prereg_amendment.json', dict(utc=datetime.now(timezone.utc).isoformat(), reason=__doc__, sweep_single=sw,
                                      soft=dict(orders=soft), pmf_classes_total=len(PMF)))
    print('amendment written')


if __name__ == '__main__':
    main()
