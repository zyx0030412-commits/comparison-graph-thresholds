"""Each forecast is computed and saved before any measurement on projected features.
Writes results/prereg.json (timestamped)."""
import json, time
from datetime import datetime, timezone
from multiprocessing import Pool
import numpy as np
from mt import *

PLAN = dict(
    items="node = (question, turn, model) response; 960 nodes; nodes with identical features in both models are merged (12 aliases)",
    features="Qwen2.5-0.5B/1.5B-Instruct fp32, prism protocol (last 256 prompt tokens, first 128 response tokens, mean last hidden state); "
             "3 nested random orthonormal projections (seeds 54011-54013), 160 columns, centered over all nodes and scaled to unit mean square",
    blocks="80 questions permuted with seed 54001 into 16 blocks of 5 questions (both turns). B5: calibration blocks 0-3, test 4-15. "
           "B10 (secondary): pairs of consecutive B5 blocks; calibration 0-1, test 2-7",
    designs="on the undirected pairs judged non-tie by both humans and GPT-4 within the block: H0-H4 one random human vote per pair; "
            "G the GPT-4 vote; R0-R4 fair coins; Hall all non-tie human votes on these pairs; Rall0-2 fair coins on the Hall rows. "
            "H, G, R share m, n, q; Hall and Rall share theirs. Ties (incl. GPT-4 'tie (inconsistent)') are dropped",
    forecasts="iso = Theorem-3 isotropic lower median from the graph oriented by the design's votes (graphs.graph cone=True; component PMFs by canonical class, 16384 MC samples); "
              "cov = lower median of 127 Corollary-6 simulations (Gaussian projections of the fixed features, observed signs, separation.simulate method 1); "
              "rank q raw; counts rescaled by one constant chosen on calibration blocks (measured_widths/calibrate.py rules: const in 1..max grid, "
              "log m, pairs m and nodes n with c in 0.25..2 step 0.025; tie-break |c-1|), separately for T and the peak, per model and panel; "
              "secondary: rank_cal and iso_cal with the same rule",
    measurements="T = separation.onset with the exact simplex LP on nested widths up to min(feature rank, 160) for each instance x projection seed; "
                 "held-out CE curves at ridge 1e-6, 1e-4 (main), 1e-2 on widths 1..min(160, ceil(1.5q)+2); held-out = human non-tie votes on all questions outside the block; "
                 "peak = heads.peak rule on the seed-averaged curve (interior argmax, drop >= .02 nats at 0.7d and 1.4d)",
    metrics="E1 = median relative error of each forecast vs measured T over test instance x seed; E3 = median relative error vs the peak (lambda 1e-4) over test instances; "
            "unpassed peaks count as error 1; 95% percentile bootstrap over test blocks (5000 resamples, seed 54051), paired differences vs iso. "
            "Shift: per block, median T over draws x seeds per design type; contrasts G-H, R-H (equal m,n,q) and Rall-Hall, all 16 B5 blocks; "
            "observed vs iso- and cov-predicted shift: median with block bootstrap CI, sign agreement, Spearman correlation",
    sweep_single="pools: non-tie human (all votes, duplicates kept) and GPT-4 votes on test questions (test pools) and on calibration questions (cal pools); "
                 "10 random orders each (seed [54005, pool, order]); widths d in {32,64,128} on test pools, {16,32,64} on cal pools; "
                 "m* = first number of votes at which the LP at width d is not separable (grid step 10, exact by bisection inside the step); "
                 "forecasts: iso = first m with Theorem-3 median T(m) > d; raw m=d; raw q(m)>=d; calibrated m=c*d, q(m)>=c*d, n(m)>=c*d with c in 0.25..8 step 0.025 chosen on cal pools",
    sweep_soft="pool: distinct human-judged pairs on test questions, target (wins + ties/2 + 1)/(votes + 2); 10 random orders (seed [54007, order]); "
               "zero-ridge fit after each added pair up to min(pool, 4d); held-out CE on human non-tie votes on calibration questions; "
               "peak = argmax over m of the seed-averaged held-out CE; forecasts: Theorem 1 m_q = first m with q(m) >= d; count m = d",
    primary="(P1) B5 test, lambda 1e-4: is iso's E1 and E3 below that of pairs_cal, nodes_cal, const (paired bootstrap CI of count-iso excludes 0)? "
            "(P2) does iso predict the sign of the observed G-H and R-H shifts in most blocks, with the observed median shift CI excluding 0? "
            "(P3) sample-wise single votes: is iso's median relative error for m* below the count rules? "
            "(P4) soft labels: is |m_peak - m_q|/m_peak below |m_peak - d|/m_peak?",
)


def cycles(rows, y):
    A = arcs(rows, y)
    S = set(A)
    conflicts = sum(1 for a, b in S if (b, a) in S)//2
    nodes = sorted({v for e in A for v in e})
    adj = {v: set() for v in nodes}
    und = {v: set() for v in nodes}
    for a, b in S:
        adj[a].add(b); und[a].add(b); und[b].add(a)
    tri = cyc = 0
    for a in nodes:
        for b in und[a]:
            if b <= a: continue
            for c in und[a] & und[b]:
                if c <= b: continue
                tri += 1
                if (b in adj[a] and c in adj[b] and a in adj[c]) or (a in adj[b] and b in adj[c] and c in adj[a]):
                    cyc += 1
    return dict(conflict_pairs=conflicts, triangles=tri, cyclic_triangles=cyc)


def design_job(arg):
    pi, panel, b = arg
    X = {t: features(t) for t in TAGS}
    out = []
    for di, (name, typ, rows, y) in enumerate(designs(panel, b)):
        q, h, cdf = iso_median(arcs(rows, y))
        rec = dict(panel=panel, block=b, design=name, type=typ, m=len(rows), n=len({v for r in rows for v in r}), q=q,
                   iso=h, iso_cdf=cdf, **cycles(rows, y))
        for t in TAGS:
            r = feature_rank(X[t], rows)
            lim = min(r, NCOL)
            T = cov_forecast(X[t], rows, y, lim, [54004, pi, b, di, int(t)])
            rec[f'rank_{t}'] = r
            rec[f'cov_{t}'] = lower_median(T)
            rec[f'cov_draws_{t}'] = T
        out.append(rec)
    return out


def pools():
    H, G = load_votes()
    bl = blocks()['B5']
    qt = {q for i in bl['test'] for q in bl['blocks'][i]}
    qc = {q for i in bl['cal'] for q in bl['blocks'][i]}
    P = {}
    for name, V in (('human', H), ('gpt4', G)):
        for part, qs in (('test', qt), ('cal', qc)):
            P[f'{name}_{part}'] = [(v['a'], v['b'], v['y']) for v in V if v['y'] != .5 and v['q'] in qs]
    return P, qt, qc


def soft_pool(qt):
    H, _ = load_votes()
    acc = {}
    for v in H:
        if v['q'] not in qt: continue
        p = up(v['a'], v['b'])
        w = v['y'] if p == (v['a'], v['b']) else 1-v['y']
        s = acc.setdefault(p, [0., 0])
        s[0] += w; s[1] += 1
    pairs = sorted(acc)
    return pairs, np.array([(acc[p][0]+1)/(acc[p][1]+2) for p in pairs])


POOLS = ('human_test', 'human_cal', 'gpt4_test', 'gpt4_cal')


def order(pool, o, size, groups=None):
    """o < 100: uniformly random order (seed [54005, pool, o]). o >= 100 (amendment, before any
    measurement): question-clustered order - groups (question, turn) in random order, votes in random
    order within each group (seed [54008, pool, o])."""
    if o < 100:
        return np.random.default_rng([54005, POOLS.index(pool), o]).permutation(size)
    rng = np.random.default_rng([54008, POOLS.index(pool), o])
    g = np.asarray(groups)
    ids = rng.permutation(np.unique(g))
    return np.concatenate([rng.permutation(np.flatnonzero(g == k)) for k in ids])


def sweep_keys(arg):
    pool, o = arg
    P, _, _ = pools()
    votes = [P[pool][i] for i in order(pool, o, len(P[pool]), [a//6 for a, _, _ in P[pool]])]
    keys = set(); comp = {}
    par = {}
    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b, y in votes:
        e = (a, b) if y == 1 else (b, a)
        ra, rb = f(a), f(b)
        A = comp.pop(ra, set()) | comp.pop(rb, set()) if ra != rb else comp.pop(ra, set())
        if ra != rb: par[ra] = rb
        A = A | {e}
        comp[f(a)] = A
        keys.add(canon(A))
    return keys


def sweep_iso(arg):
    pool, o = arg
    P, _, _ = pools()
    votes = [P[pool][i] for i in order(pool, o, len(P[pool]), [a//6 for a, _, _ in P[pool]])]
    comp = {}; key = {}; par = {}
    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    T = []; Q = []; N = []
    nodes = set(); q = 0
    for a, b, y in votes:
        e = (a, b) if y == 1 else (b, a)
        ra, rb = f(a), f(b)
        nodes.update((a, b))
        if ra != rb:
            A = comp.pop(ra, set()) | comp.pop(rb, set()); key.pop(ra, None); key.pop(rb, None)
            par[ra] = rb; q += 1
        else:
            A = comp.pop(ra, set()); key.pop(ra, None)
        A = A | {e}
        r = f(a); comp[r] = A; key[r] = canon(A)
        joint = np.ones(1)
        for k in key.values():
            joint = np.convolve(joint, PMF[k])
        cdf = [2*joint[q-d+1::2].sum() for d in range(1, q+1)]
        if q and joint[0] < 1-1e-14: cdf[-1] = 1.
        h = next((i+1 for i, v in enumerate(cdf) if v >= .5-1e-12), None)
        T.append(np.inf if h is None else h); Q.append(q); N.append(len(nodes))
    T = np.array(T, float); Q = np.array(Q); N = np.array(N)
    ds = SWEEP_D if pool.endswith('test') else CAL_D
    first = lambda mask: int(np.argmax(mask))+1 if mask.any() else None
    return dict(pool=pool, order=o, M=len(votes), T_iso=T, q=Q, n=N,
                m_iso={d: first(T > d) for d in ds}, m_qraw={d: first(Q >= d) for d in ds})


def init():
    load_pmf()


def main():
    t0 = time.time()
    with Pool(16, initializer=init) as pool:
        P, qt, qc = pools()
        jobs = [(o_pool, o) for o_pool in POOLS for o in range(NORDER)]
        keys = set().union(*pool.map(sweep_keys, jobs))
        for panel in ('B5', 'B10'):
            for b in range(len(blocks()[panel]['blocks'])):
                for name, typ, rows, y in designs(panel, b):
                    keys |= {canon(A) for A in split(arcs(rows, y))[1]}
        print('classes', len(keys), 'new', ensure_pmf(keys, pool), round(time.time()-t0), flush=True)
    with Pool(16, initializer=init) as pool:
        djobs = [(pi, panel, b) for pi, panel in enumerate(('B5', 'B10')) for b in range(len(blocks()[panel]['blocks']))]
        inst = [r for chunk in pool.map(design_job, djobs, chunksize=1) for r in chunk]
        print('designs', len(inst), round(time.time()-t0), flush=True)
        sw = pool.map(sweep_iso, jobs, chunksize=1)
        print('sweeps', len(sw), round(time.time()-t0), flush=True)
    pairs, ys = soft_pool(qt)
    soft = []
    for o in range(NORDER):
        perm = np.random.default_rng([54007, o]).permutation(len(pairs))
        Q = np.array([rank_q([pairs[i] for i in perm[:m]])[0] for m in range(1, len(pairs)+1)])
        soft.append(dict(order=o, q=Q, m_q={d: int(np.argmax(Q >= d))+1 if (Q >= d).any() else None for d in SWEEP_D}, m_count={d: d for d in SWEEP_D}))
    put('prereg.json', dict(utc=datetime.now(timezone.utc).isoformat(), plan=PLAN, blocks=blocks(), alias=alias(),
                            instances=inst, sweep_single=sw, soft=dict(pairs=len(pairs), orders=soft),
                            pools={k: len(v) for k, v in P.items()}, pmf_classes=len(keys)))
    print('block forecasts saved', round(time.time()-t0))


if __name__ == '__main__':
    main()
