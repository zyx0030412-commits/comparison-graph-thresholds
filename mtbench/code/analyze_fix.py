"""Metrics for the corrected single-vote sweep (sweep_single_fixed.json).
For m_star (first prefix with a finite estimate), use the original forecasts and
calibration constants (calibration.json 'sweep_single'); constants re-derived from the corrected
calibration pools are reported alongside as a check.
Endpoint m_unique (added after the forecasts: first prefix with full column rank d and no separating direction): iso and iso_cal
restricted to prefixes with q(m) >= d; count rules use the same constants.
Cov (added after the forecasts, sweep_cov_fixed.json) for both endpoints. Writes results/metrics_sweep_single_fixed.csv,
results/metrics_sweep_fixed.json."""
import json
import numpy as np
from mt import *
import analyze as AN

FAM = AN.FAM


def first(arr, c, start=0):
    arr = np.asarray(arr)
    ok = np.flatnonzero(arr[start:] >= c)
    return int(ok[0]+start)+1 if len(ok) else np.inf


def first_gt(T, c, start=0):
    T = np.asarray(T, float)
    ok = np.flatnonzero(T[start:] > c)
    return int(ok[0]+start)+1 if len(ok) else np.inf


def forecasts(f, d, rules, restricted):
    T = np.asarray(f['T_iso'], float); q = np.asarray(f['q'])
    s = (first(q, d)-1) if restricted else 0          # index of the first prefix with q(m) >= d
    if not np.isfinite(s): return None
    s = int(s)
    out = dict(iso=first_gt(T, d, s), m_raw=float(d), q_raw=first(q, d))
    if rules:
        out.update(m_cal=round(rules['m_cal']*d), q_cal=first(q, rules['q_cal']*d), n_cal=first(f['n'], rules['n_cal']*d),
                   iso_cal=first_gt(T, rules['iso_cal']*d, s))
    return out


def metrics(recs, fc, rules_all, endpoint, restricted, cov=None):
    rows = []
    obs = lambda r: np.inf if r[endpoint] is None else r[endpoint]
    for judge, tag, fam, calfam in [(j, t, f, c) for j in ('human', 'gpt4') for t in TAGS for f in ('random', 'clustered') for c in (f, 'pooled')]:
        rules = rules_all[f'{judge}_{tag}_{calfam}']
        for d in SWEEP_D:
            sel = [r for r in recs if r['pool'] == f'{judge}_test' and r['tag'] == tag and r['d'] == d and FAM[fam](r['order'])]
            y = np.array([obs(r) for r in sel], float)
            F = [forecasts(fc[r['pool'], r['order']], d, rules, restricted) for r in sel]
            ords = np.array([r['order'] % 100 for r in sel])
            row = dict(endpoint=endpoint, judge=judge, tag=tag, family=fam, calibrated_on=calfam, d=d, n=len(sel),
                       median=float(np.median(y)), q25=float(np.percentile(y, 25)), q75=float(np.percentile(y, 75)),
                       never=int(np.isinf(y).sum()), changed_vs_old=int(sum(obs(r) != (np.inf if r['m_star_old'] is None else r['m_star_old']) for r in sel)),
                       q_at=float(np.median([fc[r['pool'], r['order']]['q'][int(obs(r))-1] for r in sel if np.isfinite(obs(r))])))
            keys = list(F[0])
            if cov is not None:
                keys.append('cov')
            for k in keys:
                if k == 'cov':
                    p = np.array([cov[r['pool'], r['order'], tag, d] for r in sel], float)
                else:
                    p = np.array([f[k] for f in F], float)
                e = AN.errors(p, y)
                row[k+'_pred'] = float(np.median(p)); row[k+'_err'] = float(np.median(e))
                row[k+'_err_lo'], row[k+'_err_hi'] = AN.ci([e[ords == o] for o in range(NORDER)])
            rows.append(row)
    return rows


def main():
    pre = get('prereg.json'); amend = get('prereg_amendment.json')
    fc = {(r['pool'], r['order']): r for r in pre['sweep_single']+amend['sweep_single']}
    fx = get('sweep_single_fixed.json')
    recs = fx['records']
    rules_pre = json.loads((R/'calibration.json').read_text())['sweep_single']
    # constants re-derived from corrected calibration pools (check only)
    _, rules_new = AN.sweep_single(pre, dict(records=recs), amend)
    same = {k: rules_pre[k] == rules_new[k] for k in rules_pre}
    covp = R/'sweep_cov_fixed.json'
    cov_s = cov_u = None
    if covp.exists():
        cr = get(covp.name)['records']
        cov_s = {(r['pool'], r['order'], r['tag'], r['d']): r['cov'] for r in cr}
        cov_u = {(r['pool'], r['order'], r['tag'], r['d']): r['cov_unique'] for r in cr}
    rows = metrics(recs, fc, rules_pre, 'm_star', False, cov_s) + metrics(recs, fc, rules_pre, 'm_unique', True, cov_u)
    AN.write_csv('metrics_sweep_single_fixed.csv', rows)
    changed = [dict(pool=r['pool'], order=r['order'], tag=r['tag'], seed=r['seed'], d=r['d'], old=r['m_star_old'], m_star=r['m_star'],
                    m_unique=r['m_unique'], m_full=r['m_full'], nonsep_before_full=r['nonsep_before_full'])
               for r in recs if r['m_star'] != r['m_star_old']]
    nonmono = [r for r in recs if r['nonmonotone']]
    summ = dict(paths=len(recs), changed_m_star=len(changed), changed=changed,
                nonmonotone_paths=len(nonmono),
                nonmonotone_cells=sorted({(r['pool'], r['order']) for r in nonmono}),
                m_unique_differs_from_m_star=int(sum(r['m_unique'] != r['m_star'] for r in recs)),
                m_unique_vs_old_equal=int(sum(r['m_unique'] == r['m_star_old'] for r in recs)),
                verify_checked=int(sum(r.get('verify_checked', 0) for r in recs)),
                verify_violations=int(sum(len(r.get('verify_violations', [])) for r in recs)),
                crosscheck_points=int(sum(r['crosscheck_points'] for r in recs)),
                crosscheck_disagree=int(sum(len(r['crosscheck_disagree']) for r in recs)),
                sv_rel_at_full_min=float(min(r['sv_rel_at_full'] for r in recs if r['m_full'])),
                sv_rel_before_full_max=float(max(r['sv_rel_before_full'] for r in recs if r['m_full'])),
                m_full_none=int(sum(r['m_full'] is None for r in recs)),
                m_star_before_full=int(sum(r['m_star'] is not None and r['m_full'] is not None and r['m_star'] < r['m_full'] for r in recs)),
                old_switch_after_full=int(sum(r['m_star_old'] is not None and r['m_full'] is not None and r['m_star_old'] >= r['m_full'] for r in recs)),
                rules_original=rules_pre, rules_rederived_equal=same,
                methods=dict(sum((__import__('collections').Counter(r['methods']) for r in recs), __import__('collections').Counter())))
    put('metrics_sweep_fixed.json', dict(summary=summ, rows=rows))
    print(json.dumps({k: v for k, v in summ.items() if k not in ('changed',)}, default=str)[:3000])
    for r in rows:
        if r['calibrated_on'] == r['family']:
            print(r['endpoint'], r['judge'], r['tag'], r['family'], r['d'], r['median'], 'iso', r['iso_pred'], round(r['iso_err'], 3),
                  'mcal', round(r['m_cal_err'], 3), 'qcal', round(r['q_cal_err'], 3), 'm=d', round(r['m_raw_err'], 3), 'q=d', round(r['q_raw_err'], 3),
                  'cov', round(r.get('cov_err', np.nan), 3))


if __name__ == '__main__':
    main()
