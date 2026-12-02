"""Directed component cones and incidence rank."""
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from scipy.optimize import nnls
from scipy.sparse.csgraph import connected_components
from common import key

def components(edges):
    nodes=sorted({v for e in edges for v in e})
    idx={n:i for i,n in enumerate(nodes)}
    B=np.zeros((len(edges),len(nodes)))
    for i,(a,b) in enumerate(edges):
        B[i,idx[a]]=1;B[i,idx[b]]=-1
    adj=abs(B).T@abs(B)
    k,labs=connected_components(adj,directed=False)
    return B,{n:int(labs[i]) for i,n in enumerate(nodes)},len(nodes)-k

@lru_cache(None)
def face_pmf(n,arcs):
    q=n-1
    if n==2:
        return np.array([.5,.5]) if len(arcs)==1 else np.array([1.,0.])
    indeg=Counter(b for a,b in arcs)
    outdeg=Counter(a for a,b in arcs)
    rng=np.random.default_rng(int(key(81021,n,arcs)[:16],16))
    g=rng.normal(size=(4096,n))
    centers=[i for i in range(n) if max(outdeg[i],indeg[i])==q]
    if len(arcs)==q and centers:
        c=centers[0]
        if indeg[c]:g=-g
        leaves=np.sort(np.delete(g,c,axis=1),axis=1)[:,::-1]
        level=g[:,c].copy();pool=np.zeros(len(g),int)
        for leaf in leaves.T:
            bind=leaf>level
            level[bind]=(level[bind]*(pool[bind]+1)+leaf[bind])/(pool[bind]+2)
            pool+=bind
        dims=q-pool
    else:
        B=np.zeros((len(arcs),n))
        for j,(a,b) in enumerate(arcs):B[j,a]=1;B[j,b]=-1
        dims=[]
        for z in g:
            dual=nnls(B.T,-z,maxiter=500)[0]
            v=z+B.T@dual
            assert min(B@v)>-1e-7
            eq=B[abs(B@v)<1e-8]
            dims.append(q-(np.linalg.matrix_rank(eq) if len(eq) else 0))
    return np.bincount(dims,minlength=n)/len(g)

def graph(edges,cone=False):
    B,lab,q=components(edges)
    spec=np.linalg.eigvalsh(B.T@B)
    trace=float(sum(1/spec[-q:])) if q else 0.
    if not cone:return q,trace,lab,None
    by=defaultdict(set)
    for a,b in edges:by[lab[a]].add((a,b))
    joint=np.ones(1)
    for arcs in by.values():
        ind=Counter(b for a,b in arcs);out=Counter(a for a,b in arcs)
        ns=sorted({v for a in arcs for v in a},key=lambda v:(ind[v],out[v],v))
        ix={v:j for j,v in enumerate(ns)}
        canon=tuple(sorted((ix[a],ix[b]) for a,b in arcs))
        joint=np.convolve(joint,face_pmf(len(ns),canon))
    cdf=[2*joint[q-d+1::2].sum() for d in range(1,q+1)]
    if q and joint[0]<1-1e-14:cdf[-1]=1.
    h=next((i+1 for i,v in enumerate(cdf) if v>=.5-1e-12),None)
    return q,trace,lab,h


