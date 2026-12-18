"""Brier scores and width decisions against the 64 new projection seeds (rules fixed in
p0_prereg.json). Writes results/p0_metrics.json and results/p0_metrics.csv."""
import csv
import numpy as np
from mt import *

METHODS = ('iso', 'cov', 'Tm', 'Tq', 'permcov', 'reg')
BOOT = 5000


def main():
    pre = get('p0_prereg.json'); meas = get('p0_measure.json')
    alphas = [str(a) for a in pre['alphas']]
    T = {}
    for r in meas['records']:
        T.setdefault((r['tag'], r['block'], r['design']), []).append(r['T'])
    blocks_ = sorted({i['block'] for i in pre['instances']})
    rows = []; out = dict(prereg_utc=pre['utc'], measure_utc=meas['utc'], cov_runtime=pre['cov_runtime'], per_tag={})
    for tag in TAGS:
        per_block = {m: [] for m in METHODS+('oracle_insample',)}
        dec = {m: {a: dict(width=[], fail=[], over=[]) for a in alphas} for m in METHODS+('oracle',)}
        for b in blocks_:
            acc = {m: {'H': [], 'G': []} for m in per_block}
            dacc = {m: {a: {'H': [], 'G': []} for a in alphas} for m in dec}
            for ins in [i for i in pre['instances'] if i['block'] == b]:
                q = ins['q']; t = np.asarray(T[tag, b, ins['design']], float)
                assert len(t) == 64
                d = np.arange(1, q+1)
                I = (t[:, None] <= d[None, :]).astype(float)          # 64 x q: no finite MLE at width d
                Fhat = I.mean(0)
                for m in METHODS:
                    F = np.asarray(ins[tag]['F'][m], float)
                    acc[m][ins['type']].append(float(np.mean((F[None, :]-I)**2)))
                acc['oracle_insample'][ins['type']].append(float(np.mean(Fhat*(1-Fhat))))
                for a in alphas:
                    for m in METHODS+('oracle',):
                        if m == 'oracle':
                            ok = np.flatnonzero(Fhat <= float(a)+1e-12); w = int(ok.max()+1) if len(ok) else 0
                        else:
                            w = ins[tag]['decision'][m][a]
                        f = float(np.mean(t <= w)) if w > 0 else 0.
                        dacc[m][a][ins['type']].append((w, f))
            for m in per_block:
                per_block[m].append(np.mean([np.mean(acc[m][s]) for s in ('H', 'G')]))
            for m in dec:
                for a in alphas:
                    dec[m][a]['width'].append(np.mean([np.mean([w for w, _ in dacc[m][a][s]]) for s in ('H', 'G')]))
                    dec[m][a]['fail'].append(np.mean([np.mean([f for _, f in dacc[m][a][s]]) for s in ('H', 'G')]))
                    dec[m][a]['over'].append(np.mean([np.mean([f > float(a) for _, f in dacc[m][a][s]]) for s in ('H', 'G')]))
        idx = np.random.default_rng(54071).integers(0, len(blocks_), size=(BOOT, len(blocks_)))
        res = dict(brier={}, decision={})
        for m in per_block:
            v = np.array(per_block[m])
            e = dict(mean=float(v.mean()), lo=float(np.percentile(v[idx].mean(1), 2.5)), hi=float(np.percentile(v[idx].mean(1), 97.5)))
            for ref in ('cov', 'Tm'):
                dv = v-np.array(per_block[ref])
                e[f'minus_{ref}'] = float(dv.mean())
                e[f'minus_{ref}_lo'] = float(np.percentile(dv[idx].mean(1), 2.5)); e[f'minus_{ref}_hi'] = float(np.percentile(dv[idx].mean(1), 97.5))
                e[f'blocks_better_than_{ref}'] = int(np.sum(dv < 0))
            res['brier'][m] = e
            rows.append(dict(tag=tag, metric='brier', method=m, alpha='', **e))
        for m in dec:
            res['decision'][m] = {}
            for a in alphas:
                W = np.array(dec[m][a]['width']); Fl = np.array(dec[m][a]['fail']); O = np.array(dec[m][a]['over'])
                e = dict(width=float(W.mean()), fail=float(Fl.mean()), fail_lo=float(np.percentile(Fl[idx].mean(1), 2.5)),
                         fail_hi=float(np.percentile(Fl[idx].mean(1), 97.5)), frac_instances_over_budget=float(O.mean()),
                         worst_block_fail=float(Fl.max()))
                res['decision'][m][a] = e
                rows.append(dict(tag=tag, metric='decision', method=m, alpha=a, **e))
        res['per_block_brier'] = {m: [float(x) for x in v] for m, v in per_block.items()}
        out['per_tag'][tag] = res
    # Apply the criteria fixed before measurement.
    beats = all(out['per_tag'][t]['brier']['Tm']['minus_cov_lo'] > 0 for t in TAGS)
    dec_ok = all(out['per_tag'][t]['decision']['cov']['0.1']['fail'] <= .10 and
                 out['per_tag'][t]['decision']['cov']['0.1']['width'] >= out['per_tag'][t]['decision']['Tm']['0.1']['width']-1 for t in TAGS)
    out['verdict'] = dict(cov_beats_Tm_brier_both_models=bool(beats), cov_decision_claim=bool(beats and dec_ok))
    put('p0_metrics.json', out)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(R/'p0_metrics.csv', 'w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    for t in TAGS:
        print(t, {m: round(v['mean'], 4) for m, v in out['per_tag'][t]['brier'].items()})
        for a in alphas:
            print(' ', a, {m: (round(v[a]['width'], 2), round(v[a]['fail'], 3)) for m, v in out['per_tag'][t]['decision'].items()})
    print(out['verdict'])


if __name__ == '__main__':
    main()
