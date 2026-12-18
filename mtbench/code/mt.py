"""Shared definitions for the MT-Bench validation: blocks, designs, bases, forecasts."""
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from separation import onset, fast, lp

W = Path(__file__).resolve().parents[1]
R = W/'results'
TAGS = ('05', '15')
SEEDS = (54011, 54012, 54013)          # projection seeds
NCOL = 160                             # columns of each nested projection
LAM = (1e-6, 1e-4, 1e-2)               # main ridge = 1e-4 (index 1)
NH, NR, NRALL = 5, 5, 3                # human-vote draws, fair-coin draws, fair-coin draws on H-all
SWEEP_D = (32, 64, 128)
CAL_D = (16, 32, 64)
NORDER = 10


@lru_cache(None)
def alias():
    """Nodes with identical frozen features in both models (identical prompt and response tokens)
    are one item: map each to the smallest such index."""
    a = list(range(960))
    X5, X15 = features('05'), features('15')
    for i in range(960):
        for j in range(i):
            if a[j] == j and np.array_equal(X5[i], X5[j]) and np.array_equal(X15[i], X15[j]):
                a[i] = j; break
    return a


@lru_cache(None)
def load_votes():
    """Votes with aliased node ids; comparisons between identical items are dropped."""
    V = json.loads((W/'data/votes.json').read_text())
    al = alias()
    out = []
    for name in ('human', 'gpt4'):
        rows = []
        for v in V[name]:
            v = dict(v, a=al[v['a']], b=al[v['b']], key=up(v['a'], v['b']))
            if v['a'] != v['b']:
                rows.append(v)
        out.append(rows)
    return tuple(out)


@lru_cache(None)
def blocks():
    q = np.array(sorted({v['q'] for v in load_votes()[0]}))
    assert len(q) == 80
    perm = np.random.default_rng(54001).permutation(q)
    b5 = [sorted(perm[5*i:5*i+5].tolist()) for i in range(16)]
    return dict(B5=dict(blocks=b5, cal=[0, 1, 2, 3], test=list(range(4, 16))),
                B10=dict(blocks=[b5[2*i]+b5[2*i+1] for i in range(8)], cal=[0, 1], test=list(range(2, 8))))


def up(a, b):
    return (a, b) if a < b else (b, a)


def base_designs(qs):
    """Designs on one 5-question block. Rows (a, b) with y=1 if a wins."""
    H, G = load_votes()
    qs = set(qs)
    hv = defaultdict(list); gv = defaultdict(list)
    for v in H:
        if v['q'] in qs and v['y'] != .5:
            hv[v['key']].append((v['a'], v['b'], v['y']))
    for v in G:
        if v['q'] in qs and v['y'] != .5:
            gv[v['key']].append((v['a'], v['b'], v['y']))
    C = sorted(set(hv) & set(gv))
    assert all(len(gv[p]) == 1 for p in C)
    return C, hv, gv


@lru_cache(None)
def designs(panel, b):
    """List of (name, type, rows, y) for block b of a panel; B10 designs are unions of B5 draws."""
    if panel == 'B10':
        out = []
        for k, (n1, t1, r1, y1) in enumerate(designs('B5', 2*b)):
            n2, t2, r2, y2 = designs('B5', 2*b+1)[k]
            assert n1 == n2
            out.append((n1, t1, r1+r2, np.concatenate([y1, y2])))
        return out
    qs = blocks()['B5']['blocks'][b]
    C, hv, gv = base_designs(qs)
    out = []
    for k in range(NH):
        rng = np.random.default_rng([54002, b, k])
        rows = []; y = []
        for p in C:
            a, c, w = hv[p][rng.integers(len(hv[p]))]
            rows.append((a, c)); y.append(w)
        out.append((f'H{k}', 'H', rows, np.array(y)))
    rows = [(gv[p][0][0], gv[p][0][1]) for p in C]
    out.append(('G', 'G', rows, np.array([gv[p][0][2] for p in C])))
    for k in range(NR):
        rng = np.random.default_rng([54003, b, k])
        out.append((f'R{k}', 'R', [(hv[p][0][0], hv[p][0][1]) for p in C], rng.integers(0, 2, len(C)).astype(float)))
    allrows = [(a, c) for p in C for a, c, _ in hv[p]]
    ally = np.array([w for p in C for _, _, w in hv[p]])
    out.append(('Hall', 'Hall', allrows, ally))
    for k in range(NRALL):
        rng = np.random.default_rng([54006, b, k])
        out.append((f'Rall{k}', 'Rall', list(allrows), rng.integers(0, 2, len(allrows)).astype(float)))
    return out


def arcs(rows, y):
    return [(a, b) if w == 1 else (b, a) for (a, b), w in zip(rows, y)]


def rank_q(rows):
    """Graph rank q = nodes - components (union-find)."""
    par = {}
    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in rows:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    nodes = set(par)
    roots = {f(x) for x in nodes}
    return len(nodes)-len(roots), len(nodes), par


PMF = {}            # canonical class -> face-dimension PMF (filled by load_pmf / ensure_pmf)
S_MC = 16384        # Monte Carlo samples per canonical class
_PERM = {}


def _closure(n, A):
    M = np.zeros((n, n), bool)
    for a, b in A:
        M[a, b] = True
    for k in range(n):
        M |= M[:, [k]] & M[[k], :]
    return M


def canon(A):
    """Canonical key of one component's order cone: strongly connected classes (equal scores)
    with their sizes, and the strict order between classes, minimized over relabelings."""
    ns = sorted({v for a in A for v in a})
    ix = {v: j for j, v in enumerate(ns)}
    n = len(ns)
    M = _closure(n, [(ix[a], ix[b]) for a, b in A])
    cls = []
    seen = set()
    for i in range(n):
        if i in seen: continue
        c = [j for j in range(n) if j == i or (M[i, j] and M[j, i])]
        seen.update(c); cls.append(c)
    k = len(cls)
    w = np.array([len(c) for c in cls])
    O = np.array([[M[c1[0], c2[0]] and not M[c2[0], c1[0]] for c2 in cls] for c1 in cls])
    if k not in _PERM:
        import itertools
        _PERM[k] = np.array(list(itertools.permutations(range(k))))
    P = _PERM[k]
    keys = np.concatenate([w[P], O[P[:, :, None], P[:, None, :]].reshape(len(P), -1)], axis=1)
    best = keys[np.lexsort(keys.T[::-1])[0]]
    return f"{k}|" + ",".join(map(str, best[:k])) + "|" + "".join(map(str, best[k:].astype(int)))


def representative(key):
    k, ws, bits = key.split('|'); k = int(k); ws = list(map(int, ws.split(',')))
    O = np.array(list(map(int, bits))).reshape(k, k)
    start = np.concatenate([[0], np.cumsum(ws)]); n = int(start[-1])
    A = []
    for c in range(k):
        mem = list(range(start[c], start[c+1]))
        if len(mem) == 2: A += [(mem[0], mem[1]), (mem[1], mem[0])]
        elif len(mem) > 2: A += [(mem[i], mem[(i+1) % len(mem)]) for i in range(len(mem))]
    for c1 in range(k):
        for c2 in range(k):
            if O[c1, c2]: A.append((int(start[c1]), int(start[c2])))
    return n, A


def pmf_mc(key, S=S_MC):
    """face_pmf of graphs.py (general nnls branch; exact for n<=2 and for {0}) on the class representative."""
    from scipy.optimize import nnls
    n, A = representative(key)
    q = n-1
    k = int(key.split('|')[0])
    if k == 1:                      # one strongly connected class: cone {0}
        out = np.zeros(n); out[0] = 1.; return out
    if n == 2:
        return np.array([.5, .5])
    B = np.zeros((len(A), n))
    for j, (a, b) in enumerate(A): B[j, a] = 1; B[j, b] = -1
    from common import key as hkey
    g = np.random.default_rng(int(hkey(54100, key)[:16], 16)).normal(size=(S, n))
    dims = np.empty(S, int)
    for t, z in enumerate(g):
        dual = nnls(B.T, -z, maxiter=500)[0]
        v = z+B.T@dual
        assert min(B@v) > -1e-7
        eq = B[abs(B@v) < 1e-8]
        dims[t] = q-(np.linalg.matrix_rank(eq) if len(eq) else 0)
    return np.bincount(dims, minlength=n)/S


def split(arcs_):
    q, n, par = rank_q(arcs_)
    def f(x):
        while par[x] != x:
            x = par[x]
        return x
    by = defaultdict(set)
    for a, b in arcs_:
        by[f(a)].add((a, b))
    return q, list(by.values())


def load_pmf():
    p = R/'pmf_cache.json'
    if p.exists():
        PMF.update({k: np.array(v) for k, v in json.loads(p.read_text()).items()})


def ensure_pmf(keys, pool=None):
    load_pmf()
    miss = sorted(set(keys)-set(PMF))
    if miss:
        res = pool.map(pmf_mc, miss, chunksize=4) if pool is not None else list(map(pmf_mc, miss))
        PMF.update(dict(zip(miss, res)))
        old = json.loads((R/'pmf_cache.json').read_text()) if (R/'pmf_cache.json').exists() else {}
        old.update({k: PMF[k].tolist() for k in miss})
        (R/'pmf_cache.json').write_text(json.dumps(old))
    return len(miss)


def iso_median(arcs_, comps=None):
    """Theorem-3 isotropic lower median of T (np.inf if the cone is {0}); graphs.graph(cone=True)
    with component PMFs looked up by canonical class. Returns (q, median, cdf)."""
    q, parts = split(arcs_) if comps is None else comps
    joint = np.ones(1)
    for A in parts:
        joint = np.convolve(joint, PMF[canon(A)])
    cdf = [2*joint[q-d+1::2].sum() for d in range(1, q+1)]
    if q and joint[0] < 1-1e-14:
        cdf[-1] = 1.
    h = next((i+1 for i, v in enumerate(cdf) if v >= .5-1e-12), None)
    return q, (np.inf if h is None else h), np.clip(cdf, 0, 1)


def features(tag):
    return np.load(W/f'data/features_{tag}.npz')['X'].astype(float)


def bases(tag):
    X = features(tag)
    ctr = X.mean(0); scale = np.sqrt(np.mean((X-ctr)**2))
    out = []
    for seed in SEEDS:
        Q, T = np.linalg.qr(np.random.default_rng(seed).normal(size=(X.shape[1], NCOL)), mode='reduced')
        Q *= np.sign(np.diag(T))
        out.append((X-ctr)@Q/scale)
    return out


def diff(Z, rows):
    a, b = np.asarray(rows, dtype=int).reshape(-1, 2).T
    return Z[a]-Z[b]


def feature_rank(X, rows):
    return int(np.linalg.matrix_rank(diff(X, rows)))


def cov_forecast(X, rows, y, limit, seed, reps=127):
    """Feature-covariance forecast (Corollary 7 / separation.simulate method 1): nested Gaussian
    projections of the fixed features, observed vote signs, exact recession test."""
    nodes = sorted({v for r in rows for v in r})
    pos = {v: i for i, v in enumerate(nodes)}
    f = X[nodes]-X[nodes].mean(0)
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    k = int(np.sum(s > s.max()*1e-12))
    root = u[:, :k]*s[:k]
    ed = np.array([(pos[a], pos[b]) for a, b in rows])
    sg = 2*np.asarray(y)-1
    rng = np.random.default_rng(seed)
    T = []
    for _ in range(reps):
        z = root @ rng.normal(size=(k, limit))
        T.append(onset((z[ed[:, 0]]-z[ed[:, 1]])*sg[:, None], limit, fast))
    T = np.sort(np.array(T, float))
    return T


def lower_median(a):
    a = np.sort(np.asarray(a, float))
    return float(a[(len(a)-1)//2])


def peak(vals, grid):
    """heads.peak on an arbitrary grid: interior argmax with a drop >= .02 at 0.7d and 1.4d."""
    vals = np.asarray(vals); grid = np.asarray(grid)
    if not np.all(np.isfinite(vals)):
        return None
    j = int(np.argmax(vals))
    if j in (0, len(grid)-1):
        return None
    d = grid[j]
    l = min(j-1, int(np.argmin(abs(grid-.7*d)))); r = max(j+1, int(np.argmin(abs(grid-1.4*d))))
    return int(d) if min(vals[j]-vals[l], vals[j]-vals[r]) >= .02 else None


def heldout(qs_excluded=None, qs_included=None):
    """Human non-tie votes outside (or inside) a question set: rows, y."""
    H, _ = load_votes()
    keep = [v for v in H if v['y'] != .5 and
            ((qs_excluded is not None and v['q'] not in qs_excluded) or (qs_included is not None and v['q'] in qs_included))]
    return [(v['a'], v['b']) for v in keep], np.array([v['y'] for v in keep])


def grid_for(q):
    return np.arange(1, min(NCOL, int(np.ceil(1.5*q))+2)+1)


def put(name, obj):
    def native(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x))
    s = json.dumps(obj, default=native, indent=None, separators=(',', ':'))
    s = s.replace('Infinity', '"inf"').replace('NaN', 'null')
    (R/name).write_text(s+'\n')


def get(name):
    def fix(o):
        if isinstance(o, dict): return {k: fix(v) for k, v in o.items()}
        if isinstance(o, list): return [fix(v) for v in o]
        if o == 'inf': return np.inf
        return o
    return fix(json.loads((R/name).read_text()))


LP_FALLBACKS = []


def robust_lp(a):
    """separation.lp; when HiGHS returns an unrecognized status, fall back to the independent
    inequality-form LP, then to the Stiemke test (each fallback is logged)."""
    from separation import independent_lp
    try:
        return lp(a)
    except ArithmeticError:
        try:
            r = bool(independent_lp(a)); LP_FALLBACKS.append(('independent_lp', a.shape)); return r
        except ArithmeticError:
            r = bool(fast(a)); LP_FALLBACKS.append(('fast', a.shape)); return r
