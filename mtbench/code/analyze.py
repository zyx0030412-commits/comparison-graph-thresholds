"""Calibration (on calibration blocks/pools only), forecast errors with block bootstrap, H/G/R shifts,
and sample-wise results. Writes results/calibration.json, metrics_*.csv, metrics.json."""
import csv, json, sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr
from mt import *

BOOT = 5000
CAL_T = ('const', 'log', 'pairs_cal', 'nodes_cal', 'rank_cal', 'iso_cal')
METHODS = ('iso', 'cov', 'rank', 'pairs', 'nodes') + CAL_T


def errors(p, t):
    p, t = np.broadcast_arrays(np.asarray(p, float), np.asarray(t, float))
    out = np.ones(p.shape)
    v = np.isfinite(p) & np.isfinite(t)
    out[v] = abs(p[v]-t[v])/t[v]
    out[np.isinf(p) & np.isinf(t)] = 0
    return out


def nearest(x, grid):
    x = np.atleast_1d(np.asarray(x, float))
    out = np.full(x.shape, np.inf)
    f = np.isfinite(x)
    out[f] = grid[np.searchsorted((grid[:-1]+grid[1:])/2, x[f]-1e-12)]
    return out


def raw(rule, r):
    return {'const': 1., 'log': np.log(r['m']), 'pairs_cal': r['m'], 'nodes_cal': r['n'], 'rank_cal': r['q'],
            'iso_cal': r['iso']}[rule]


def choices(rule, gmax):
    if rule == 'const': return np.arange(1, gmax+1, dtype=float)
    if rule == 'log': return np.arange(10, 1281)/40
    return np.arange(10, 81)/40


def calibrate(rows, target, grid):
    rules = {}
    y = np.array([r[target] for r in rows], float)
    for rule in CAL_T:
        x = np.array([raw(rule, r) for r in rows], float)
        best = min(choices(rule, grid[-1]), key=lambda c: (np.median(errors(nearest(x*c, grid), y)), abs(c-1), c))
        rules[rule] = float(best)
    return rules


def predict(r, meth, rules, grid, tag):
    if meth in CAL_T:
        return nearest(raw(meth, r)*rules[meth], grid)[0]
    x = {'iso': r['iso'], 'cov': r[f'cov_{tag}'], 'rank': r['q'], 'pairs': r['m'], 'nodes': r['n']}[meth]
    return nearest(x, grid)[0]


def boot_idx(n, seed=54051):
    return np.random.default_rng(seed).integers(0, n, size=(BOOT, n))


def ci(vals_by_block, stat=np.median):
    """vals_by_block: list of arrays (one per block). Percentile CI of stat over pooled resampled blocks."""
    idx = boot_idx(len(vals_by_block))
    est = [stat(np.concatenate([vals_by_block[i] for i in ix])) for ix in idx]
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def block_panel(panel, tag, pre, meas):
    inst = {(r['panel'], r['block'], r['design']): r for r in pre['instances']}
    recs = [m for m in meas if m['tag'] == tag and m['panel'] == panel]
    bl = blocks()[panel]
    grid = np.arange(1, NCOL+1, dtype=float)
    rows_t = []; rows_p = []
    for m in recs:
        r = dict(inst[(panel, m['block'], m['design'])])
        assert r['m'] == m['m'] and r['q'] == m['q'] and r[f'rank_{tag}'] == m['rank']
        r['part'] = 'cal' if m['block'] in bl['cal'] else 'test'
        for s, t in enumerate(m['T']):
            rows_t.append(dict(r, seed=s, T=np.inf if t is None else t))
        pk = m['peaks']
        rows_p.append(dict(r, peak=np.nan if pk[1] is None else pk[1], peak_lo=np.nan if pk[0] is None else pk[0],
                           peak_hi=np.nan if pk[2] is None else pk[2], T_med=float(np.median([np.inf if t is None else t for t in m['T']]))))
    rules = dict(T=calibrate([r for r in rows_t if r['part'] == 'cal'], 'T', grid),
                 peak=calibrate([r for r in rows_p if r['part'] == 'cal'], 'peak', grid),
                 peak_lo=calibrate([r for r in rows_p if r['part'] == 'cal'], 'peak_lo', grid),
                 peak_hi=calibrate([r for r in rows_p if r['part'] == 'cal'], 'peak_hi', grid))
    test_blocks = bl['test']
    out = []
    E = {}
    for target, rows, key in (('T', rows_t, 'T'), ('peak', rows_p, 'peak'), ('peak_lo', rows_p, 'peak_lo'), ('peak_hi', rows_p, 'peak_hi')):
        test = [r for r in rows if r['part'] == 'test']
        for meth in METHODS:
            pred = np.array([predict(r, meth, rules[target], grid, tag) for r in test])
            err = errors(pred, [r[key] for r in test])
            E[target, meth] = (err, np.array([r['block'] for r in test]), np.array([r['type'] for r in test]))
    for target in ('T', 'peak', 'peak_lo', 'peak_hi'):
        for meth in METHODS:
            err, blk, typ = E[target, meth]
            byb = [err[blk == b] for b in test_blocks]
            lo, hi = ci(byb)
            ie, _, _ = E[target, 'iso']
            dif_byb = [(err[blk == b], ie[blk == b]) for b in test_blocks]
            idx = boot_idx(len(test_blocks))
            dd = [np.median(np.concatenate([dif_byb[i][0] for i in ix]))-np.median(np.concatenate([dif_byb[i][1] for i in ix])) for ix in idx]
            row = dict(panel=panel, tag=tag, target=target, method=meth, n=len(err), median_err=float(np.median(err)), lo=lo, hi=hi,
                       minus_iso=float(np.median(err)-np.median(ie)), minus_iso_lo=float(np.percentile(dd, 2.5)), minus_iso_hi=float(np.percentile(dd, 97.5)),
                       scale=rules[target].get(meth))
            for t in ('H', 'G', 'R', 'Hall', 'Rall'):
                row['err_'+t] = float(np.median(err[typ == t]))
            out.append(row)
    # T vs peak agreement and peak pass rates
    test_p = [r for r in rows_p if r['part'] == 'test']
    extra = dict(panel=panel, tag=tag, rules=rules,
                 peak_pass={str(lam): float(np.mean([np.isfinite(r[k]) for r in test_p])) for lam, k in zip(LAM, ('peak_lo', 'peak', 'peak_hi'))},
                 T_vs_peak_err=float(np.median(errors([r['T_med'] for r in test_p], [r['peak'] for r in test_p]))),
                 T_vs_peak_err_lo=float(np.median(errors([r['T_med'] for r in test_p], [r['peak_lo'] for r in test_p]))),
                 T_vs_peak_err_hi=float(np.median(errors([r['T_med'] for r in test_p], [r['peak_hi'] for r in test_p]))),
                 iso_vs_peak_by_lambda={str(lam): float(np.median(errors([r['iso'] for r in test_p], [r[k] for r in test_p]))) for lam, k in zip(LAM, ('peak_lo', 'peak', 'peak_hi'))},
                 fit_failures=int(sum(m['fit_failures'] for m in recs)), maxgrad=float(max(m['maxgrad'] for m in recs)),
                 T_infinite=int(sum(np.isinf(r['T']) for r in rows_t)), rank_deficient=int(sum(r[f'rank_{tag}'] < r['q'] for r in rows_p)))
    return out, extra, rows_t, rows_p


def shifts(panel, tag, rows_t, rows_p):
    by = defaultdict(lambda: defaultdict(list))
    for r in rows_t:
        by[r['block'], r['type']]['T'].append(r['T'])
    for r in rows_p:
        by[r['block'], r['type']]['iso'].append(r['iso'])
        by[r['block'], r['type']]['cov'].append(r[f'cov_{tag}'])
        by[r['block'], r['type']]['peak'].append(r['peak'])
        by[r['block'], r['type']]['q'].append(r['q'])
        by[r['block'], r['type']]['cyc'].append(r['cyclic_triangles'])
        by[r['block'], r['type']]['tri'].append(r['triangles'])
        by[r['block'], r['type']]['conf'].append(r['conflict_pairs'])
    nb = len(blocks()[panel]['blocks'])
    med = lambda b, t, k: float(np.nanmedian(by[b, t][k])) if len(by[b, t][k]) else np.nan
    out = []; per_block = []
    for b in range(nb):
        per_block.append({f'{k}_{t}': med(b, t, k) for t in ('H', 'G', 'R', 'Hall', 'Rall') for k in ('T', 'iso', 'cov', 'peak', 'q', 'cyc', 'tri', 'conf')})
        per_block[-1]['block'] = b
    for c1, c0 in (('G', 'H'), ('R', 'H'), ('R', 'G'), ('Rall', 'Hall')):
        res = dict(panel=panel, tag=tag, contrast=f'{c1}-{c0}')
        for k in ('T', 'iso', 'cov', 'peak'):
            v = np.array([p[f'{k}_{c1}']-p[f'{k}_{c0}'] for p in per_block])
            f = np.isfinite(v)
            res[f'{k}_shift'] = float(np.median(v[f])) if f.any() else np.nan
            res[f'{k}_shift_n'] = int(f.sum())
            if f.sum() > 1:
                idx = boot_idx(int(f.sum()))
                est = np.median(v[f][idx], axis=1)
                res[f'{k}_shift_lo'], res[f'{k}_shift_hi'] = float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))
            res[f'{k}_rel_shift'] = float(np.nanmedian([(p[f'{k}_{c1}']-p[f'{k}_{c0}'])/p[f'q_{c0}'] for p in per_block]))
        obs = np.array([p[f'T_{c1}']-p[f'T_{c0}'] for p in per_block])
        for k in ('iso', 'cov'):
            pr = np.array([p[f'{k}_{c1}']-p[f'{k}_{c0}'] for p in per_block])
            f = np.isfinite(obs) & np.isfinite(pr)
            res[f'{k}_sign_agree'] = float(np.mean(np.sign(pr[f]) == np.sign(obs[f])))
            res[f'{k}_sign_agree_nonzero'] = float(np.mean(np.sign(pr[f & (obs != 0)]) == np.sign(obs[f & (obs != 0)]))) if (f & (obs != 0)).any() else np.nan
            res[f'{k}_spearman'] = float(spearmanr(pr[f], obs[f])[0]) if f.sum() > 2 and np.std(pr[f]) > 0 and np.std(obs[f]) > 0 else np.nan
            res[f'{k}_mae'] = float(np.median(abs(pr[f]-obs[f])))
        res['obs_positive_blocks'] = int(np.sum(obs > 0)); res['obs_negative_blocks'] = int(np.sum(obs < 0)); res['blocks'] = nb
        out.append(res)
    return out, per_block


FAM = {'random': lambda o: o < 100, 'clustered': lambda o: o >= 100, 'pooled': lambda o: True}


def sweep_single(pre, sw, amend):
    fc = {(r['pool'], r['order']): r for r in pre['sweep_single'] + amend['sweep_single']}
    recs = sw['records']
    def first(arr, c):
        arr = np.asarray(arr)
        return int(np.argmax(arr >= c))+1 if (arr >= c).any() else np.inf
    def forecasts(r, rules):
        f = fc[r['pool'], r['order']]; d = r['d']
        T = np.asarray(f['T_iso'], float)
        out = dict(iso=f['m_iso'][str(d)] if f['m_iso'][str(d)] is not None else np.inf,
                   m_raw=float(d), q_raw=first(f['q'], d))
        if rules:
            out.update(m_cal=round(rules['m_cal']*d), q_cal=first(f['q'], rules['q_cal']*d), n_cal=first(f['n'], rules['n_cal']*d),
                       iso_cal=(int(np.argmax(T > rules['iso_cal']*d))+1 if (T > rules['iso_cal']*d).any() else np.inf))
        return out
    obs = lambda r: np.inf if r['m_star'] is None else r['m_star']
    rules = {}
    for judge, tag, fam in [(j, t, f) for j in ('human', 'gpt4') for t in TAGS for f in FAM]:
        if True:
            cal = [r for r in recs if r['pool'] == f'{judge}_cal' and r['tag'] == tag and FAM[fam](r['order'])]
            y = np.array([obs(r) for r in cal])
            rr = {}
            cs = np.arange(10, 321)/40
            for name in ('m_cal', 'q_cal', 'n_cal', 'iso_cal'):
                def err(c):
                    p = []
                    for r in cal:
                        f = fc[r['pool'], r['order']]; d = r['d']
                        if name == 'm_cal': p.append(round(c*d))
                        elif name == 'q_cal': p.append(first(f['q'], c*d))
                        elif name == 'n_cal': p.append(first(f['n'], c*d))
                        else:
                            T = np.asarray(f['T_iso'], float); p.append(int(np.argmax(T > c*d))+1 if (T > c*d).any() else np.inf)
                    return (np.median(errors(p, y)), abs(c-1), c)
                rr[name] = float(min(cs, key=err))
            rules[judge, tag, fam] = rr
    rows = []
    for judge, tag, fam, calfam in [(j, t, f, c) for j in ('human', 'gpt4') for t in TAGS for f in ('random', 'clustered')
                                    for c in (f, 'pooled')]:
            for d in SWEEP_D:
                sel = [r for r in recs if r['pool'] == f'{judge}_test' and r['tag'] == tag and r['d'] == d and FAM[fam](r['order'])]
                y = np.array([obs(r) for r in sel])
                F = [forecasts(r, rules[judge, tag, calfam]) for r in sel]
                ords = np.array([r['order'] % 100 for r in sel])
                row = dict(judge=judge, tag=tag, family=fam, calibrated_on=calfam, d=d, n=len(sel), m_star_median=float(np.median(y)), m_star_q25=float(np.percentile(y, 25)),
                           m_star_q75=float(np.percentile(y, 75)), never=int(np.isinf(y).sum()), nonmonotone=int(sum(r['nonmonotone'] for r in sel)),
                           q_at_m_star=float(np.median([fc[r['pool'], r['order']]['q'][int(r['m_star'])-1] for r in sel if r['m_star'] is not None])))
                for k in F[0]:
                    p = np.array([f[k] for f in F], float)
                    e = errors(p, y)
                    row[k+'_pred_median'] = float(np.median(p)); row[k+'_err'] = float(np.median(e))
                    byo = [e[ords == o] for o in range(NORDER)]
                    row[k+'_err_lo'], row[k+'_err_hi'] = ci(byo)
                rows.append(row)
    return rows, {f'{j}_{t}_{f}': v for (j, t, f), v in rules.items()}


def sweep_soft(pre, sw, amend):
    qa = {r['order']: np.array(r['q']) for r in pre['soft']['orders'] + amend['soft']['orders']}
    recs = sw['records']
    rows = []; per = []
    for tag, fam in [(t, f) for t in TAGS for f in ('random', 'clustered')]:
        for d in SWEEP_D:
            res = []
            for o in [o for o in range(200) if FAM[fam](o) and o in qa]:
                sel = [r for r in recs if r['tag'] == tag and r['d'] == d and r['order'] == o]
                ms = np.array(sel[0]['ms'])
                curve = np.nanmean([r['risk'] for r in sel], axis=0)
                j = int(np.nanargmax(curve)); mp = int(ms[j])
                mq = int(np.argmax(qa[o] >= d))+1
                pk = peak(curve, ms)
                res.append(dict(order=o, m_peak=mp, q_at_peak=int(qa[o][mp-1]), m_q=mq, prominent=pk is not None,
                                err_rank=abs(mq-mp)/mp, err_count=abs(d-mp)/mp, peak_height=float(curve[j]),
                                fails=int(sum(r['fit_failures'] for r in sel))))
            per += [dict(tag=tag, family=fam, d=d, **x) for x in res]
            er = np.array([x['err_rank'] for x in res]); ec = np.array([x['err_count'] for x in res])
            idx = boot_idx(NORDER)
            rows.append(dict(tag=tag, family=fam, d=d, m_peak_median=float(np.median([x['m_peak'] for x in res])),
                             q_at_peak_median=float(np.median([x['q_at_peak'] for x in res])),
                             m_q_median=float(np.median([x['m_q'] for x in res])), prominent=int(sum(x['prominent'] for x in res)),
                             exact_rank_hits=int(sum(x['m_q'] == x['m_peak'] for x in res)),
                             err_rank=float(np.median(er)), err_rank_lo=float(np.percentile(np.median(er[idx], 1), 2.5)), err_rank_hi=float(np.percentile(np.median(er[idx], 1), 97.5)),
                             err_count=float(np.median(ec)), err_count_lo=float(np.percentile(np.median(ec[idx], 1), 2.5)), err_count_hi=float(np.percentile(np.median(ec[idx], 1), 97.5)),
                             fit_failures=int(sum(x['fails'] for x in res))))
    return rows, per


def write_csv(name, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(R/name, 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def main():
    pre = get('prereg.json')
    allm = []; allx = []; alls = []; allblk = []
    for panel in ('B5', 'B10'):
        meas = []
        for part in ('cal', 'test'):
            p = R/f'measure_{panel}_{part}.json'
            if p.exists(): meas += get(p.name)['records']
        if not meas: continue
        for tag in TAGS:
            m, x, rt, rp = block_panel(panel, tag, pre, meas)
            allm += m; allx.append(x)
            s, pb = shifts(panel, tag, rt, rp)
            alls += s; allblk += [dict(panel=panel, tag=tag, **p) for p in pb]
    write_csv('metrics_forecast.csv', allm); write_csv('metrics_shift.csv', alls); write_csv('shift_blocks.csv', allblk)
    out = dict(forecast=allm, extra=allx, shift=alls)
    if (R/'sweep_single.json').exists():
        rows, rules = sweep_single(pre, get('sweep_single.json'), get('prereg_amendment.json'))
        write_csv('metrics_sweep_single.csv', rows); out['sweep_single'] = rows; out['sweep_single_rules'] = rules
    if (R/'sweep_soft.json').exists():
        rows, per = sweep_soft(pre, get('sweep_soft.json'), get('prereg_amendment.json'))
        write_csv('metrics_sweep_soft.csv', rows); write_csv('sweep_soft_orders.csv', per); out['sweep_soft'] = rows
    if (R/'sweep_cov_old.json').exists() and (R/'sweep_single.json').exists():
        cov = {(r['pool'], r['order'], r['tag'], r['d']): r['cov'] for r in get('sweep_cov_old.json')['records']}
        recs = get('sweep_single.json')['records']
        ph = []
        for judge in ('human', 'gpt4'):
            for tag in TAGS:
                for fam in ('random', 'clustered'):
                    for d in SWEEP_D:
                        sel = [r for r in recs if r['pool'] == f'{judge}_test' and r['tag'] == tag and r['d'] == d and FAM[fam](r['order'])]
                        y = np.array([np.inf if r['m_star'] is None else r['m_star'] for r in sel])
                        p = np.array([cov[r['pool'], r['order'], tag, d] for r in sel], float)
                        e = errors(p, y); ords = np.array([r['order'] % 100 for r in sel])
                        lo, hi = ci([e[ords == o] for o in range(NORDER)])
                        ph.append(dict(judge=judge, tag=tag, family=fam, d=d, added_after_forecasts=True, cov_pred_median=float(np.median(p)),
                                       m_star_median=float(np.median(y)), cov_err=float(np.median(e)), cov_err_lo=lo, cov_err_hi=hi))
        write_csv('metrics_sweep_cov_old.csv', ph); out['sweep_cov_old'] = ph
    put('metrics.json', out)
    put('calibration.json', {f"{x['panel']}_{x['tag']}": x['rules'] for x in allx} | ({'sweep_single': out.get('sweep_single_rules')} if 'sweep_single_rules' in out else {}))
    print('done')


if __name__ == '__main__':
    main()
