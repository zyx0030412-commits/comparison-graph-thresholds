"""Measure T by exact LP on 64 new nested orthonormal projections (seeds 56001-56064, same construction
as mt.bases) for the B5 test-block H/G instances. Requires results/p0_prereg.json (written first); records its
sha256 and timestamp. Writes results/p0_measure.json."""
import hashlib, time
from multiprocessing import Pool
import numpy as np
from separation import onset
from mt import *

TYPES = ('H', 'G')


def basis(tag, seed):
    X = features(tag)
    ctr = X.mean(0); scale = np.sqrt(np.mean((X-ctr)**2))
    Q, T = np.linalg.qr(np.random.default_rng(seed).normal(size=(X.shape[1], NCOL)), mode='reduced')
    Q *= np.sign(np.diag(T))
    return (X-ctr)@Q/scale


def job(arg):
    tag, seed = arg
    z = basis(tag, seed)
    X = features(tag)
    out = []
    LP_FALLBACKS.clear()
    for b in blocks()['B5']['test']:
        for name, typ, rows, y in designs('B5', b):
            if typ not in TYPES: continue
            rank = feature_rank(X, rows); lim = min(rank, NCOL)
            t = onset(diff(z, rows)*(2*y-1)[:, None], lim, robust_lp)
            out.append(dict(block=b, design=name, type=typ, tag=tag, seed=seed, T=t, rank=rank, q=rank_q(rows)[0], limit=lim))
    return out, list(LP_FALLBACKS)


def low_priority():
    try:
        import psutil
        psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:
        pass


def main():
    low_priority()
    p = R/'p0_prereg.json'
    assert p.exists(), 'Save the probability forecasts before measuring T.'
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    pre = get('p0_prereg.json')
    t0 = time.time()
    jobs = [(t, s) for t in TAGS for s in pre['new_seeds']]
    with Pool(6, initializer=low_priority) as pool:
        res = pool.map(job, jobs, chunksize=1)
    recs = [r for o, _ in res for r in o]; fb = [f for _, f in res for f in f]
    put('p0_measure.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%S'), prereg_sha256=h, prereg_utc=pre['utc'],
                                records=recs, lp_fallbacks=fb, seconds=round(time.time()-t0)))
    print('Measured', len(recs), 'records; T inf', sum(np.isinf(r['T']) for r in recs), 'fallbacks', len(fb),
          'rank<q', sum(r['rank'] < r['q'] for r in recs), round(time.time()-t0), 's', flush=True)


if __name__ == '__main__':
    main()
