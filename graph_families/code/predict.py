"""Graph-only forecasts. This module has no evaluation-data loader."""
from collections import Counter
import numpy as np
from scipy.optimize import nnls, lsq_linear
from scipy.special import expit
from common import COPIES,FAMILIES,FRESH,benchmark,RESULTS,digest,dump,graph,utc

def face_index(B, sign, g):
    # Moreau: project onto polar cone {-D.T u: u>=0}; remainder is isotonic.
    D = sign[:,None]*B
    try:
        u = nnls(D.T, -g, maxiter=150)[0]
    except (RuntimeError,np.linalg.LinAlgError):
        u = lsq_linear(D.T,-g,bounds=(0,np.inf),method="bvls",tol=1e-13).x
    projection = g + D.T@u
    margins = D@projection
    if margins.min() < -1e-8 or abs((g-projection)@projection) > 1e-8:
        raise ArithmeticError("isotonic projection KKT residual")
    tight = B[np.abs(margins)<1e-8]
    active_rank = np.linalg.matrix_rank(tight) if len(tight) else 0
    return B.shape[1]-1-active_rank

def simulate(B, law, rng, n):
    counts = Counter()
    for _ in range(n):
        p = .5 if law=="fair" else expit(B @ rng.normal(0,2**-.5,size=B.shape[1]))
        signs = np.where(rng.random(len(B))<p,1.,-1.)
        counts[face_index(B,signs,rng.normal(size=B.shape[1]))]+=1
    return np.array([counts[k]/n for k in range(B.shape[1])])

def predict(i, law):
    name = FAMILIES[i]
    rng = np.random.default_rng(73101+i+20*(law=="BT"))
    B = graph(name)
    v = simulate(B,law,rng,20000)
    joint = np.array([1.])
    for _ in range(COPIES[i]):
        joint = np.convolve(joint,v)
    q = len(joint)-1
    # Probability the entire cone is zero: on a connected component this is
    # exactly strong connectivity. Force this endpoint only if separately known.
    integer = np.arange(1,q+1)
    raw_cdf = np.array([2*joint[q-d+1::2].sum() for d in integer])
    grid = FRESH if i<2 else benchmark
    cdf = np.clip(raw_cdf[np.minimum(grid,q)-1],0.,1.)
    median = int(integer[raw_cdf>=.5][0])
    peak = int(grid[np.argmin(abs(grid-median))])
    shoulders = None
    if i>=2:
        shoulders = [int(grid[np.argmin(abs(grid-c*q))]) for c in [.7,1.4]]
    return dict(graph=name,law=law,components=COPIES[i],q=q,m=len(B)*COPIES[i],
                component_volumes=v,delta=COPIES[i]*(np.arange(len(v))@v),
                grid=grid,cdf=cdf,integer_median=median,grid_median=int(grid[cdf>=.5][0]),
                weak_candidate=peak,benchmark_shoulders=shoulders,
                weak_window_peak=peak if shoulders is None or shoulders[0]<peak<shoulders[1] else None,
                strong_peak=None if i<2 else "unscored",mc_draws=20000)
def main():
    records = [predict(i,law) for i in range(4) for law in (["fair","BT"] if i<2 else ["BT"])]
    dump(RESULTS/"predictions.json",dict(records=records))

if __name__=="__main__":
    main()
