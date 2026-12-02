"""cone graph-only BT-order cone simulator (no feature/observed-vote input)."""
import numpy as np
from scipy.optimize import nnls,lsq_linear
from scipy.special import expit
from common import GRID
def component(edges,seed):
    n=1+max(max(pair) for pair in edges)
    B=np.zeros((len(edges),n))
    for j,(a,b) in enumerate(edges): B[j,a]=1; B[j,b]=-1
    rng=np.random.default_rng(seed)
    counts=np.zeros(n)
    for _ in range(20000):
        p=expit(B @ rng.normal(0,2**-.5,size=n))
        D=np.where(rng.random(len(B))<p,1.,-1.)[:,None]*B
        g=rng.normal(size=n)
        try: u=nnls(D.T,-g,maxiter=150)[0]
        except (np.linalg.LinAlgError,RuntimeError): u=lsq_linear(D.T,-g,bounds=(0,np.inf),method='bvls',tol=1e-13).x
        projection=g+D.T@u
        assert min(D@projection)>-1e-8 and abs((g-projection)@projection)<1e-8
        tight=B[abs(D@projection)<1e-8]
        active=np.linalg.matrix_rank(tight) if len(tight) else 0
        counts[n-1-active]+=1
    return counts/20000
def run():
    motifs={'edge':[(0,1)],'cycle4':[(0,1),(1,2),(2,3),(3,0)],'path4':[(0,1),(1,2),(2,3)]}
    pmfs={k:component(motifs[k],73101+i) for i,k in enumerate(sorted(motifs))}
    result={}
    for f,parts in [('low',['edge']*8+['cycle4']*4),('high',['path4']*8)]:
        pmf=np.array([1.])
        for k in parts: pmf=np.convolve(pmf,pmfs[k])
        q=len(pmf)-1
        cdf=np.clip([2*pmf[q-d+1::2].sum() for d in range(1,q+1)],0,1)
        first=int(np.nonzero(cdf>=.5)[0][0])+1
        result[f]=dict(q=q,cdf=cdf,median_integer=first,peak=int(GRID[np.argmin(abs(GRID-first))]),
                       grid_onset=int(GRID[np.flatnonzero(cdf[np.minimum(GRID,q)-1]>=.5)[0]]))
    return dict(pmfs=pmfs,families=result)

