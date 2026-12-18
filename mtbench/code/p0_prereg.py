"""Probabilistic forecast of F(d) = Pr(T <= d) (no finite unpenalized
estimate at width d) and a width decision, on B5 designs H (H0-H4) and G. Everything here is computed from
data that existed before this step (prereg.json, measure_B5_cal.json, the fixed features) and is written to
results/p0_prereg.json with a UTC timestamp before any of the 64 new projection seeds is drawn
(p0_measure.py refuses to run without this file and records its sha256).

Forecasts (per instance; d = 1..q):
  iso      Theorem-3 isotropic CDF (prereg.json iso_cdf)
  cov      empirical CDF of the 127 archived Corollary-6 draws (prereg.json cov_draws_<tag>)
  Tm       judge-specific empirical CDF of T/m on the 4 calibration blocks (same type H or G, same model,
           measured T of the 3 original seeds): F(d) = mean(T_i/m_i <= d/m)
  Tq       same with T/q
  permcov  vote-permuted cov control: the cov simulation with the sign vector randomly permuted across the
           edges in every draw (127 draws, seed [54072, block, design index, tag])
  reg      regression of T/q on [1, directed-triangle-cycle fraction, SCC count / n] fitted by OLS on the
           calibration instances x seeds (H and G pooled, per model); predictive CDF = fitted value plus the
           empirical calibration residuals
Outcome: T by exact LP (separation.onset + mt.robust_lp, widths up to min(feature rank, 160)) on 64 NEW
nested orthonormal projections (seeds 56001-56064) of the same features, on the 12 B5 test blocks.
Metrics: mean Brier score over integer d = 1..q, averaged over the 64 seeds, the instances of a source (5 H
draws / 1 G), equal weight for H and G, then over the 12 test blocks; paired differences per block, block
bootstrap (5000, seed 54071). Decision: for budget alpha in {.05, .10 (main), .20} choose per instance the
largest d with forecast F(d) <= alpha (abstain = width 0 if none); report realized failure rate on the new
seeds and the chosen width, same aggregation; oracle = largest d with realized rate <= alpha.
Comparison rule fixed before measurement: cov improves on the judge-aware baseline Tm if the 95% bootstrap CI of
Brier(Tm) - Brier(cov) excludes 0 on both models; the decision claim additionally requires that at alpha=.10
cov's realized failure rate is <= .10 on both models and its mean width is not smaller than Tm's by more than
1 (otherwise the improvement 'comes only from choosing smaller widths')."""
import hashlib, json, time
from datetime import datetime, timezone
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from separation import onset, fast
from mt import *

TYPES = ('H', 'G')
NEW_SEEDS = list(range(56001, 56065))
ALPHAS = (.05, .10, .20)


def scc_count(rows, y):
    A = arcs(rows, y)
    nodes = sorted({v for e in A for v in e}); pos = {v: i for i, v in enumerate(nodes)}
    G = csr_matrix((np.ones(len(A)), ([pos[a] for a, _ in A], [pos[b] for _, b in A])), shape=(len(nodes),)*2)
    return int(connected_components(G, directed=True, connection='strong')[0])


def ecdf_on(vals, grid):
    v = np.sort(np.asarray(vals, float))
    return np.searchsorted(v, grid, side='right')/len(v)


def permcov(X, rows, y, limit, seed, reps=127):
    nodes = sorted({v for r in rows for v in r}); pos = {v: i for i, v in enumerate(nodes)}
    f = X[nodes]-X[nodes].mean(0)
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    k = int(np.sum(s > s.max()*1e-12)); root = u[:, :k]*s[:k]
    ed = np.array([(pos[a], pos[b]) for a, b in rows]); sg = 2*np.asarray(y)-1
    rng = np.random.default_rng(seed); T = []
    for _ in range(reps):
        z = root @ rng.normal(size=(k, limit))
        T.append(onset((z[ed[:, 0]]-z[ed[:, 1]])*rng.permutation(sg)[:, None], limit, fast))
    return np.sort(np.array(T, float))


def main():
    t0 = time.time()
    pre = get('prereg.json')
    inst = {(r['block'], r['design']): r for r in pre['instances'] if r['panel'] == 'B5'}
    cal_meas = [m for m in get('measure_B5_cal.json')['records'] if m['type'] in TYPES]
    bl = blocks()['B5']
    X = {t: features(t) for t in TAGS}
    # calibration samples
    cal = {}
    for tag in TAGS:
        for typ in TYPES:
            ms = [m for m in cal_meas if m['tag'] == tag and m['type'] == typ]
            cal[tag, typ] = dict(Tm=[(np.inf if t is None else t)/m['m'] for m in ms for t in m['T']],
                                 Tq=[(np.inf if t is None else t)/m['q'] for m in ms for t in m['T']])
    feats = {}
    for b in range(16):
        for di, (name, typ, rows, y) in enumerate(designs('B5', b)):
            if typ in TYPES:
                r = inst[b, name]
                feats[b, name] = dict(cyc_frac=r['cyclic_triangles']/r['triangles'] if r['triangles'] else 0.,
                                      scc_frac=scc_count(rows, y)/r['n'], di=di)
    reg = {}
    for tag in TAGS:
        Xr, yr = [], []
        for m in cal_meas:
            if m['tag'] != tag: continue
            f = feats[m['block'], m['design']]
            for t in m['T']:
                Xr.append([1., f['cyc_frac'], f['scc_frac']]); yr.append((np.inf if t is None else t)/m['q'])
        Xr = np.array(Xr); yr = np.array(yr)
        assert np.all(np.isfinite(yr))
        beta = np.linalg.lstsq(Xr, yr, rcond=None)[0]
        reg[tag] = dict(beta=beta, resid=yr-Xr@beta, n=len(yr))
    out = []
    cov_times = []; perm_times = []; cov_repro = []
    for b in bl['test']:
        for name, typ, rows, y in designs('B5', b):
            if typ not in TYPES: continue
            r = inst[b, name]; q = r['q']; m = r['m']; f = feats[b, name]
            grid = np.arange(1, q+1, dtype=float)
            rec = dict(block=b, design=name, type=typ, m=m, n=r['n'], q=q, cyc_frac=f['cyc_frac'], scc_frac=f['scc_frac'])
            for tag in TAGS:
                lim = min(r[f'rank_{tag}'], NCOL)
                # timing + reproduction of the archived cov draws (same seed as the block forecast)
                pi = 0; di = f['di']
                ts = time.time()
                Tc = cov_forecast(X[tag], rows, y, lim, [54004, pi, b, di, int(tag)])
                cov_times.append(time.time()-ts)
                cov_repro.append(bool(np.array_equal(Tc, np.asarray(r[f'cov_draws_{tag}'], float))))
                ts = time.time()
                Tp = permcov(X[tag], rows, y, lim, [54072, b, di, int(tag)])
                perm_times.append(time.time()-ts)
                bt = reg[tag]['beta']; pred = bt[0]+bt[1]*f['cyc_frac']+bt[2]*f['scc_frac']
                F = dict(iso=np.clip(np.asarray(r['iso_cdf'], float), 0, 1),
                         cov=ecdf_on(r[f'cov_draws_{tag}'], grid),
                         Tm=ecdf_on(np.array(cal[tag, typ]['Tm'])*m, grid),
                         Tq=ecdf_on(np.array(cal[tag, typ]['Tq'])*q, grid),
                         permcov=ecdf_on(Tp, grid),
                         reg=ecdf_on((pred+reg[tag]['resid'])*q, grid))
                assert all(len(v) == q for v in F.values())
                dec = {}
                for meth, Fv in F.items():
                    dec[meth] = {str(a): int(np.flatnonzero(Fv <= a+1e-12).max()+1) if (Fv <= a+1e-12).any() else 0 for a in ALPHAS}
                rec[tag] = dict(limit=lim, F=F, decision=dec, permcov_draws=Tp)
            out.append(rec)
        print('block', b, round(time.time()-t0), flush=True)
    plan = __doc__
    obj = dict(utc=datetime.now(timezone.utc).isoformat(), plan=plan, new_seeds=NEW_SEEDS, alphas=ALPHAS,
               calibration={f'{t}_{ty}': dict(n=len(v['Tm']), Tm_median=float(np.median(v['Tm'])), Tq_median=float(np.median(v['Tq'])))
                            for (t, ty), v in cal.items()},
               regression={t: dict(beta=v['beta'], n=v['n'], resid_sd=float(np.std(v['resid']))) for t, v in reg.items()},
               cov_runtime=dict(per_instance_seconds_median=float(np.median(cov_times)), total_seconds=float(np.sum(cov_times)),
                                instances=len(cov_times), draws=127, reproduces_archived_draws=int(sum(cov_repro)),
                                single_process=True),
               permcov_runtime_total=float(np.sum(perm_times)), instances=out)
    put('p0_prereg.json', obj)
    h = hashlib.sha256((R/'p0_prereg.json').read_bytes()).hexdigest()
    print('Probability forecasts saved', obj['utc'], h, 'cov reproduces', sum(cov_repro), '/', len(cov_repro),
          'cov median s/instance', np.median(cov_times), round(time.time()-t0), flush=True)


if __name__ == '__main__':
    main()
