"""Feature-covariance forecast (Corollary 7) of the first finite and first unique prefixes. Use the
prefix scan (scan.scan: every prefix until full column rank, then bisection). Separability need not be monotone
before full rank. Use the same draws as in the initial simulation
(seed [54060, pool, order, tag, d], 15 Gaussian projections of the fixed features per cell).
Forecast = lower median over draws of m_star (first finite estimate) and of m_unique (first finite and
unique estimate). Writes results/sweep_cov_fixed.json."""
import json, time
from multiprocessing import Pool
import numpy as np
from scan import scan
from mt import *
from prereg import pools, order
from prereg_amend import ORDERS

NDRAW = 15


def fixinf(r):
    f = lambda v: np.inf if v == 'inf' else v
    return {k: ([f(x) for x in v] if isinstance(v, list) else f(v)) for k, v in r.items()}


def job(arg):
    pool, o, tag, d = arg
    t0 = time.time()
    Pl, _, _ = pools()
    votes = [Pl[pool][i] for i in order(pool, o, len(Pl[pool]), [a//6 for a, _, _ in Pl[pool]])]
    X = features(tag)
    nodes = sorted({v for a, b, _ in votes for v in (a, b)})
    f = X[nodes]-X[nodes].mean(0)
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    k = int(np.sum(s > s.max()*1e-12)); root = u[:, :k]*s[:k]
    pos = {v: i for i, v in enumerate(nodes)}
    ed = np.array([(pos[a], pos[b]) for a, b, _ in votes]); sg = np.array([2*y-1 for _, _, y in votes])
    rng = np.random.default_rng([54060, ['human_test', 'gpt4_test'].index(pool), o, int(tag), d])
    ms, mu, nm = [], [], 0
    for _ in range(NDRAW):
        z = root @ rng.normal(size=(k, d))
        A = (z[ed[:, 0]]-z[ed[:, 1]])*sg[:, None]
        r = scan(A, d, verify=False, crosscheck=False)
        ms.append(np.inf if r['m_star'] is None else r['m_star'])
        mu.append(np.inf if r['m_unique'] is None else r['m_unique'])
        nm += r['nonmonotone']
    return dict(pool=pool, order=o, tag=tag, d=d, draws_m_star=sorted(ms), draws_m_unique=sorted(mu),
                cov=lower_median(ms), cov_unique=lower_median(mu), nonmonotone_draws=nm, seconds=round(time.time()-t0, 1))


def main():
    t0 = time.time()
    jobs = [(p, o, t, d) for p in ('human_test', 'gpt4_test') for o in ORDERS for t in TAGS for d in SWEEP_D]
    jobs.sort(key=lambda j: (-j[3], -(j[1] >= 100)))
    out = []
    part = R/'sweep_cov_fixed.partial.jsonl'       # incremental: a killed run loses nothing
    done = {}
    if part.exists():
        for line in part.read_text().splitlines():
            r = json.loads(line); done[r['pool'], r['order'], r['tag'], r['d']] = r
    out = [fixinf(r) for r in done.values()]
    jobs = [j for j in jobs if tuple(j) not in done]
    with Pool(16) as pool, open(part, 'a') as fh:
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            fh.write(json.dumps(r, default=float).replace('Infinity', '"inf"')+'\n'); fh.flush()
            out.append(r)
            if i % 20 == 0: print('progress', i, len(jobs), round(time.time()-t0), flush=True)
    put('sweep_cov_fixed.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%S'), added_after_forecasts=True, script='sweep_cov_fix.py', records=out))
    print('cov sweep fixed', len(out), round(time.time()-t0), flush=True)


if __name__ == '__main__':
    main()
