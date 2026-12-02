"""Outcome part. Calibration and saved heldout outcomes use separate directories."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import os

import numpy as np
from scipy.special import expit, logsumexp
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from design import D, GRID, PROTOCOLS, RIDGES, VIEWS, SPLITS, ALL, NEW, FAMILIES, addresses
from conditions import array, training, budget_idx
from fit import fit, geometry, separation


def labels(seed,idx,teacher,aa,bb):
    logits=teacher[idx[:,None],aa]-teacher[idx[:,None],bb]
    p=expit(logits)
    rng=np.random.default_rng([83100+seed,int(idx[0]),len(idx)])
    u=rng.random((*p.shape,8))
    votes=u<p[:,:,None]
    hard=votes[:,:,0]
    flip=logits>0
    for row in flip:
        row[rng.choice(12,2,replace=False)]^=True
    raw=votes.mean(2)
    return dict(oracle=p.ravel(),raw8=raw.ravel(),hard=hard.astype(float).ravel(),
                smooth=(.2+.6*hard).ravel(),flip2=(.2+.6*flip).ravel(),
                raw8_budget=raw.ravel()[budget_idx(seed,idx)])


def scc(y,aa,bb,chosen):
    n=len(aa)
    a=(aa+12*np.arange(n)[:,None]).ravel()[chosen]
    b=(bb+12*np.arange(n)[:,None]).ravel()[chosen]
    i=np.r_[a[y>0],b[y<1]]
    j=np.r_[b[y>0],a[y<1]]
    g=csr_matrix((np.ones(len(i)),(i,j)),shape=(12*n,12*n))
    k,c=connected_components(g,connection="strong")
    return int(k),float((c[a]!=c[b]).mean())


def test_pairs(Z,t,idx,external,order,family,aa,bb):
    def take(ids,pairs):
        a,b=pairs.T
        return Z[ids[:,None],a]-Z[ids[:,None],b],expit(t[ids[:,None],a]-t[ids[:,None],b])
    out=[take(idx,NEW),take(external,NEW)]
    comp=np.repeat(np.arange(len(FAMILIES[family])),FAMILIES[family])
    inverse=np.argsort(order,axis=1)
    a,b=ALL.T
    shared=comp[inverse[:,a]]==comp[inverse[:,b]]
    trained=[{tuple(sorted(edge)) for edge in zip(u,v)} for u,v in zip(aa,bb)]
    used=np.array([[tuple(edge) in pairs for edge in ALL] for pairs in trained])
    Xold,pold=take(idx,ALL)
    for keep in [shared&~used,~shared&~used]:
        k=keep[0].sum()
        out.append((Xold[keep].reshape(len(idx),k,Z.shape[-1]),pold[keep].reshape(len(idx),k)))
    return out


def classify_design(y,u):
    if np.all((y>0)&(y<1)):
        return "finite"
    # Remove the null space (and coordinate ill-conditioning) before the identical feasibility LP.
    return separation(u,y)


def run(task):
    phase,name,idx,seed,family,view=task
    target=Path(f"data/{phase}_fits/{name}_{seed}_{family}_{view}.npz")
    if target.exists():
        return
    idx=np.asarray(idx)
    Z=array(f"{view}_{seed}_"+("cal.npy" if phase=="cal" else "eval.npy"))
    t=array("cal_teacher.npy" if phase=="cal" else "eval_teacher.npy")
    ext=np.setdiff1d(np.arange(96),idx) if phase=="cal" else np.arange(288,384)
    A,aa,bb=training(view,seed,idx,family)
    ys=labels(seed,idx,t,aa,bb)
    order=array("order.npy")[seed,idx]
    tests=test_pairs(Z,t,idx,ext,order,family,aa,bb)
    shape=(len(PROTOCOLS),len(RIDGES),len(GRID))
    risks=[np.full(shape+(len(xs),),np.nan) for xs,_ in tests]
    diagnostics=np.full(shape+(9,),np.nan)
    extra=np.full(shape+(4,),np.nan)
    refs=array("reference.npy")
    ref_logs=[refs[h,12:16]-logsumexp(refs[h,12:16],axis=1,keepdims=True) for h in (idx,ext)]
    sep=np.zeros((len(PROTOCOLS),len(GRID)),dtype="i1")
    spectra=np.full((2,len(GRID),min(A.shape)),np.nan)
    design_radius=np.zeros((2,len(GRID)))
    graph_stats={}
    residual_scale={}
    for p,y in ys.items():
        chosen=budget_idx(seed,idx) if p=="raw8_budget" else np.arange(len(A))
        k,cross=scc(y,aa,bb,chosen)
        truth=ys["oracle"][chosen]
        mean=.2+.6*truth if p=="smooth" else truth
        var=truth*(1-truth)*(.36 if p=="smooth" else .125 if p.startswith("raw8") else 1.)
        residual_scale[p]=float(np.sum((y-mean)**2)/max(1e-15,var.sum())) if p not in ("oracle","flip2") else 1.
        graph_stats[p]=dict(nodes_present=len(set(np.r_[(aa+12*np.arange(len(idx))[:,None]).ravel()[chosen],
                                           (bb+12*np.arange(len(idx))[:,None]).ravel()[chosen]])),
             unordered_pairs=len(y),independent_votes=(len(y)*8 if p.startswith("raw8") else 0 if p in ["oracle","flip2"] else len(y)),
             human_raters=0,scoring_calls=0,strong_components=k,cross_scc=cross)
    for j,d in enumerate(GRID):
        for partial in (False,True):
            Ad=A[budget_idx(seed,idx),:d] if partial else A[:,:d]
            g=geometry(Ad)
            spectra[int(partial),j,:len(g[1])]=g[1]
            design_radius[int(partial),j]=np.linalg.norm(Ad,axis=1).max()
            active=[(i,p) for i,p in enumerate(PROTOCOLS) if (p=="raw8_budget")==partial]
            for i,p in active:
                y=ys[p]
                mode=classify_design(y,g[0])
                sep[i,j]=["finite","quasi","full"].index(mode)
                for k,lam in enumerate(RIDGES):
                    if lam==0 and mode!="finite":
                        continue
                    w,obj,grad,c=fit(g,y,lam,tol=1e-9)
                    w,obj2,grad,c=fit(g,y,lam,tol=1e-10,limit=160,start=c)
                    if abs(obj-obj2)>1e-7 or grad>=1e-7:
                        raise ArithmeticError(f"Objective/gradient stability check: {target} {p} {d} {lam} {obj} {obj2} {grad}")
                    z=Ad@w
                    ce=np.mean(np.logaddexp(0.,z)-y*z)
                    curvature=expit(z)*expit(-z)
                    if lam:
                        G=g[0].T@(curvature[:,None]*g[0])
                        fisher=G*np.outer(g[1],g[1])/len(y)
                        eig=np.maximum(0,np.linalg.eigvalsh(fisher))
                        eff=np.sum(eig/(eig+lam))
                    else:
                        eff=len(g[1])
                    hardmask=(y==0)|(y==1)
                    margin=np.min((2*y[hardmask]-1)*z[hardmask]) if hardmask.any() else np.nan
                    diagnostics[i,k,j]=[obj2,ce,grad,np.linalg.norm(w),g[1][-1],g[1][0],len(g[1]),eff,margin]
                    for split,(arr,(Xtest,ptrue)) in enumerate(zip(risks,tests)):
                        if Xtest.shape[1]:
                            ztest=Xtest[:,:,:d]@w
                            arr[i,k,j]=(np.logaddexp(0.,ztest)-ptrue*ztest).mean(1)
                            if split<2:
                                win=np.where(ztest>0,ptrue,np.where(ztest<0,1-ptrue,.5)).mean()
                                h=(idx,ext)[split]
                                log0=ref_logs[split]
                                logits=log0+(Z[h,12:16,:d]@w)/.1
                                log_new=logits-logsumexp(logits,axis=1,keepdims=True)
                                kl=np.sum(np.exp(log_new)*(log_new-log0),axis=1).mean()
                                extra[i,k,j,2*split:2*split+2]=[win,kl]
    tmp=target.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**dict(zip(SPLITS,risks)),diagnostics=diagnostics,separation=sep,
                            ledger=json.dumps(graph_stats),residual_scale=json.dumps(residual_scale),extra=extra,
                            design_singular_values=spectra,design_max_row_norm=design_radius)
    tmp.replace(target)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["cal","heldout"])
    p.add_argument("--workers",type=int,default=6)
    opt=p.parse_args()
    Path(f"data/{opt.phase}_fits").mkdir(exist_ok=True)
    jobs=[(opt.phase,*addr,v) for addr in addresses(opt.phase) for v in VIEWS]
    with ProcessPoolExecutor(opt.workers) as pool:
        for i,_ in enumerate(pool.map(run,jobs),1):
            if i%4==0:
                print(i,"/",len(jobs),flush=True)

if __name__=="__main__":
    main()

