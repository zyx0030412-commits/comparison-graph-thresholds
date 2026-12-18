"""Canonical-class PMFs (16384 samples) vs graphs.face_pmf (4096 samples) on real components,
and the resulting isotropic medians vs graphs.graph(cone=True) on whole designs."""
import json, sys
import numpy as np
from multiprocessing import Pool
from collections import Counter
from graphs import face_pmf, graph
from mt import *

def direct(A):
    ind = Counter(b for a, b in A); out = Counter(a for a, b in A)
    ns = sorted({v for a in A for v in a}, key=lambda v: (ind[v], out[v], v))
    ix = {v: j for j, v in enumerate(ns)}
    return face_pmf(len(ns), tuple(sorted((ix[a], ix[b]) for a, b in A)))

def job(arg):
    panel, b, name = arg
    d = {n: (r, y) for n, t, r, y in designs(panel, b)}[name]
    g = graph(arcs(*d), True)
    return arg, g[0], (np.inf if g[3] is None else g[3])

if __name__ == '__main__':
    with Pool(16) as pool:
        comps = []; jobs = []
        for b in range(4):
            for name, t, rows, y in designs('B5', b):
                if name in ('H0', 'G', 'R0', 'Hall', 'Rall0'):
                    comps += split(arcs(rows, y))[1]; jobs.append(('B5', b, name))
        keys = [canon(A) for A in comps]
        print('components', len(comps), 'classes', len(set(keys)), flush=True)
        ensure_pmf(keys, pool)
        sample = comps[::3]
        dpm = pool.map(direct, [frozenset(A) for A in sample])
        zs = []
        for A, p in zip(sample, dpm):
            c = PMF[canon(A)]
            se = np.sqrt(np.maximum(p*(1-p), 1/4096)/4096 + np.maximum(c*(1-c), 1/16384)/16384)
            zs.append(float(np.max(abs(p-c)/se)))
        ref = pool.map(job, jobs)
        agree = []
        for (panel, b, name), q, h in ref:
            d = {n: (r, y) for n, t, r, y in designs(panel, b)}[name]
            q2, h2, _ = iso_median(arcs(*d))
            agree.append(dict(block=b, design=name, q=q, graph_h=h, canon_h=h2))
        out = dict(n_components=len(sample), z_max=max(zs), z_q99=float(np.quantile(zs, .99)), frac_z_gt3=float(np.mean(np.array(zs) > 3)),
                   designs=agree, exact_agree=float(np.mean([a['graph_h'] == a['canon_h'] for a in agree])),
                   max_abs_diff=float(max(abs(a['graph_h']-a['canon_h']) for a in agree if np.isfinite(a['graph_h']))))
        put('check_canon.json', out)
        print({k: v for k, v in out.items() if k != 'designs'})
