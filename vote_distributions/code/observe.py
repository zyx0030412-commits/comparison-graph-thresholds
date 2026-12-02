"""All post-label measurements. Per-replicate seeds are independent of scheduling."""
import warnings
import numpy as np
from scipy.optimize import linprog, OptimizeWarning
from common import graph, geometry, fit, risk
from model import CONDITIONS, BLOCKS, GRID, PROB, RANK

TRI = graph("C3")
B = np.kron(np.eye(BLOCKS), TRI)

def votes(rng, condition):
    if CONDITIONS[condition] == "fair":
        return 2*rng.integers(2, size=(BLOCKS,3))-1
    signs = np.empty((BLOCKS,3))
    for i in range(BLOCKS):
        if rng.random() < float(PROB[condition]):
            signs[i] = rng.choice([-1,1])
        else:
            signs[i] = np.sign(TRI @ rng.permutation(3))
    return signs

def feasible(design, signs):
    # Margins z = diag(s) A v. In margin coordinates nonzero, nonnegative
    # z can be normalized to the simplex. U_perp.T z=0 enforces attainability.
    D = signs[:,None]*design
    u, singular, _ = np.linalg.svd(D, full_matrices=True)
    rank = np.count_nonzero(singular > 1e-12*singular[0])
    rows = np.vstack([np.ones(len(D)), u[:,rank:].T])
    target = np.zeros(len(rows))
    target[0] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options.*")
        for method in ("highs", "highs-ipm"):
            result = linprog(np.zeros(len(D)), A_eq=rows, b_eq=target, bounds=(0,None),
                             method=method, options=dict(primal_feasibility_tolerance=1e-9,
                             dual_feasibility_tolerance=1e-9, threads=1, presolve=method=="highs"))
            if result.status == 2:
                return False
            if result.success and np.max(np.abs(rows @ result.x - target)) < 1e-7 and min(result.x) >= -1e-8:
                return True
    raise ArithmeticError(result.message)

def onset(A, s, q):
    lo,hi = 0,q+1
    while hi-lo>1:
        d=(hi+lo)//2
        if feasible(A[:,:d], s):
            hi=d
        else:
            lo=d
    return hi if hi<=q else None

def replicate(condition, rep, measure_risk):
    def stream(k):
        return np.random.default_rng([170321,condition,rep,k])
    A=B@stream(0).normal(size=(36,36))
    signs=votes(stream(1),condition)
    cyclic=int(np.all(signs==signs[:,0:1],axis=1).sum())
    s=signs.ravel()
    t=onset(A,s,RANK)
    assert (t is None) == (cyclic == BLOCKS)
    data=[]
    if measure_risk:
        for d in GRID:
            g=geometry(A[:,:d])
            for lam in (1e-4,.01):
                w,_,grad,_ = fit(g,(s+1)/2,lam,tol=1e-9)
                assert grad<1e-7
                data.append(dict(condition=CONDITIONS[condition],rep=rep,d=d,ridge=lam,nll=risk(w),grad=grad))
    return dict(condition=CONDITIONS[condition],rep=rep,cyclic=cyclic,T="inf" if t is None else t),data

