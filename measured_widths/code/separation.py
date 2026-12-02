"""Onsets on nested columns. The observed path always uses a simplex feasibility LP."""
import warnings
import numpy as np
from scipy.optimize import OptimizeWarning, linprog, nnls

def column_space(a, full=False):
    u, s, _ = np.linalg.svd(a, full_matrices=full)
    rank = int(np.sum(s > s[0]*1e-12)) if len(s) else 0
    return u, rank

def lp(a):
    u, rank = column_space(a, True)
    if rank == 0:
        return False
    if rank == len(a):
        return True
    rows = np.vstack([np.ones(len(a)), u[:, rank:].T])
    rhs = np.zeros(len(rows))
    rhs[0] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        for method in ("highs", "highs-ipm"):
            ans = linprog(np.zeros(len(a)), A_eq=rows, b_eq=rhs, bounds=(0,None), method=method,
                          options=dict(threads=1, presolve=method=="highs", primal_feasibility_tolerance=1e-9,
                                       dual_feasibility_tolerance=1e-9))
            if ans.status == 2:
                return False
            if ans.success and min(ans.x)>=-1e-8 and max(abs(rows@ans.x-rhs))<1e-7:
                return True
    raise ArithmeticError(ans.message)

def fast(a):
    # Stiemke alternative. In orthonormal coordinates, either a positive dual
    # vector is orthogonal to the span or there exists a nonzero nonnegative margin.
    u, rank = column_space(a)
    if rank == 0:
        return False
    if rank == len(a):
        return True
    u = u[:, :rank]
    try:
        weights = 1 + nnls(u.T, -u.sum(axis=0), maxiter=4*len(a))[0]
    except (RuntimeError, np.linalg.LinAlgError):
        return lp(a)
    margin = u @ (u.T @ weights)
    if min(weights-margin)>1e-6:
        return False
    if max(margin)>1e-7 and min(margin)>=-1e-10*max(margin):
        return True
    return lp(a)

def onset(a, limit, test=lp):
    lo, hi = 0, limit+1
    while hi-lo>1:
        mid = (hi+lo)//2
        if test(a[:, :mid]):
            hi = mid
        else:
            lo = mid
    return hi if hi<=limit else np.inf

def independent_lp(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OptimizeWarning)
        out = linprog(np.zeros(a.shape[1]), A_ub=-a, b_ub=np.zeros(len(a)),
                      A_eq=a.sum(axis=0)[None,:], b_eq=[1.], bounds=(None,None),
                      options={"threads":1})
    if out.status not in (0,2):
        raise ArithmeticError(out.message)
    return out.success

def development_check(a, t, limit):
    assert all(lp(a[:,:d]) == independent_lp(a[:,:d]) == fast(a[:,:d]) == (d>=t)
               for d in sorted(set([1, limit, *[int(k) for k in (t-1,t) if 1<=k<=limit]])))
    cycle = np.array([[1.,0.],[0.,1.],[-1.,-1.]])
    quasi = np.array([[1.,0.],[-1.,0.],[0.,1.]])
    for matrix, result in ((cycle,False),(quasi,True),(np.eye(2),True)):
        assert lp(matrix)==fast(matrix)==independent_lp(matrix)==result

def encode_t(t):
    return int(t) if np.isfinite(t) else None

def simulate(f, edges, signs, events, q, streams):
    # Global centering is harmless for differences. The thin SVD is a square
    # root of the full node Gram, including cross-prompt covariances.
    f = f-f.mean(axis=0)
    u,s,vt = np.linalg.svd(f, full_matrices=False)
    k = np.sum(s>max(s)*1e-12)
    root = u[:,:k]*s[:k]
    n = len(f)
    histograms = []
    for method,rng in enumerate(streams):
        widths = []
        for rep in range(127):
            if method==2:
                z = f @ rng.normal(size=(f.shape[1],q))
            else:
                z = root @ rng.normal(size=(root.shape[1],q))
            if method==0 and events is not None:
                winners = [e[rng.integers(len(e))] for e in events]
                alt = np.array([(win,op) for win,e in zip(winners,events) for op in e if op!=win])
                a = z[alt[:,0]]-z[alt[:,1]]
            else:
                a = z[edges[:,0]]-z[edges[:,1]]
                if method==0:
                    from scipy.special import expit
                    util = rng.normal(scale=2**-.5,size=n)
                    orient = np.where(rng.random(len(a)) < expit(util[edges[:,0]]-util[edges[:,1]]),1,-1)
                else:
                    orient = signs
                a *= orient[:,None]
            widths.append(onset(a,q,fast))
        counts = np.bincount([int(t) if np.isfinite(t) else q+1 for t in widths],minlength=q+2)
        histograms.append({str(d) if d<=q else "inf":int(v) for d,v in enumerate(counts) if v})
    return histograms

def coupling_test(f, edges, signs, q):
    f = f-f.mean(0)
    u,s,v = np.linalg.svd(f,full_matrices=False)
    g = np.random.default_rng(55019).normal(size=(f.shape[1],q))
    z=f@g
    root=u*s
    assert np.allclose(root@root.T,f@f.T,rtol=1e-9,atol=1e-8)
    assert np.allclose(z,root@(v@g),rtol=1e-9,atol=1e-8)
    d = (f[edges[:,0]]-f[edges[:,1]])*signs[:,None]
    raw = onset(d@g,q)
    assert raw==onset(d@np.linalg.qr(g)[0],q)==onset(d@g,q,fast)
