"""Fit Gaussian heads on cliques and stars."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from common import (FAMILIES,FRESH,RESULTS,RIDGES,digest,dump,fit,geometry,graph,risk,
                    separation,utc,write_csv)

def thresholds(A,y,B):
    @lru_cache(None)
    def state(j):
        return separation(geometry(A[:,:FRESH[j]])[0],y)
    def first(accepted):
        lo, hi=-1,len(FRESH)
        while hi-lo>1:
            j=(lo+hi)//2
            if state(j) in accepted:
                hi=j
            else:
                lo=j
        return int(FRESH[hi]) if hi<len(FRESH) else None
    win,lose=(B*(2*y-1)[:,None]).argmax(axis=1),(B*(2*y-1)[:,None]).argmin(axis=1)
    adj=csr_matrix((np.ones(len(y)),(win,lose)),shape=(B.shape[1],B.shape[1]))
    n_scc=connected_components(adj,connection="strong",return_labels=False)
    rec=first({"quasi","full"})
    full=first({"full"}) if n_scc==B.shape[1] else None
    return rec,full,n_scc

def replicate(task):
    i,seed=task
    name=FAMILIES[i]
    B=np.kron(np.eye(12),graph(name))
    rng=np.random.default_rng([94821,i,seed])
    X=rng.normal(size=(B.shape[1],96))
    u=rng.random(len(B))
    A=B@X
    geometries=[geometry(A[:,:d]) for d in FRESH]
    rows=[]
    for law in ["fair","BT"]:
        y=(u < (.5 if law=="fair" else expit(A[:,0]/np.sqrt(2)))).astype(float)
        rec,full,scc=thresholds(A,y,B)
        for d,g in zip(FRESH,geometries):
            state="full" if full is not None and d>=full else "quasi" if rec is not None and d>=rec else "finite"
            for lam in RIDGES:
                w,_,grad,_=fit(g,y,lam,tol=1e-9)
                if grad>=1e-7:
                    raise ArithmeticError("gradient check")
                rows.append(dict(graph=name,law=law,seed=seed,d=d,ridge=lam,
                    nll=risk(w,law=="BT"),norm=np.linalg.norm(w),grad=grad,state=state,
                    first_recession=rec,first_full=full,strong_components=scc))
    return rows

def main():
    rows=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for j,part in enumerate(pool.map(replicate,[(i,k) for i in [0,1] for k in range(48)])):
            rows.extend(part)
            if j%8==7:
                print(j+1,"/ 96",flush=True)
    write_csv(RESULTS/"fresh_rows.csv",rows)
if __name__=="__main__":
    main()

