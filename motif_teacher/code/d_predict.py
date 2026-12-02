"""Theorem 4 shared shift and finite-N averaged Crofton CDF under randomized motif orientations."""
from itertools import combinations,permutations,product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from d_lp import EDGES,KS,NS,NAMES,contrasts,compressed,ROOT
def projectors(R):
    dim=R.shape[1]; eye=np.eye(dim); out=[]
    for n in range(dim):
        for ix in combinations(range(len(R)),n):
            if n:
                face=R[list(ix)]
                if np.linalg.matrix_rank(face)<n:continue
                P=eye-np.linalg.pinv(face)@face
            else:P=eye
            if any(np.allclose(P,prior[0],atol=1e-10) for prior in out):continue
            limits=R@P
            limits=limits[np.linalg.norm(limits,axis=1)>1e-10]
            out.append((P,limits))
    return out
def distances(x,ps):
    best=np.einsum('ij,ij->i',x,x)
    for P,A in ps:
        feasible=np.all(x@A.T>=0,axis=1)
        v=x[feasible]@(np.eye(len(P))-P)
        best[feasible]=np.minimum(best[feasible],np.einsum('ij,ij->i',v,v))
    return best
def volumes(m,s):
    D=contrasts(m); q=D.shape[1]; er,ir=compressed(m,s)
    if len(ir)==0: return np.eye(q+1)[0]
    if len(er): assert m==1;return np.array([.5,.5,0])
    orders=np.array(list(permutations(range(q+1))))
    inside=np.ones(len(orders),dtype=bool)
    for (a,b),v in zip(EDGES[m],s):inside &= v*(orders[:,a]-orders[:,b])>0
    solid=inside.mean()
    if q==2: return np.array([.5-solid,.5,solid])
    rays=ir/np.linalg.norm(ir,axis=1,keepdims=True)
    mid=rays.sum(axis=0);mid/=np.linalg.norm(mid)
    u=rays[0]-mid*(mid@rays[0]);u/=np.linalg.norm(u)
    v=np.cross(mid,u)
    rays=rays[np.argsort(np.arctan2(rays@v,rays@u))]
    area=0.
    for a,b in zip(rays,np.roll(rays,-1,axis=0)):
        area+=2*np.arctan2(abs(mid@np.cross(a,b)),1+mid@a+a@b+b@mid)
    polar_volume=area/(4*np.pi)
    return np.array([polar_volume,.5-solid,.5-polar_volume,solid])
def cdf(v,N):
    power=[1.]
    for _ in range(N):power=np.convolve(power,v)
    q=len(power)-1
    return np.array([2*power[q-d+1::2].sum() for d in range(q+1)])
def theory(m,k,n=160000,dev=False):
    D=contrasts(m); q=D.shape[1]; rng=np.random.default_rng([51914 if dev else 51104,m,KS.index(k)])
    h,g=rng.normal(size=(2,n,q))
    s=np.where(rng.random((n,len(D)))<expit(k*(h@D.T)),1,-1)
    groups=[]; v=np.zeros(q+1); probs=[]
    for signs in product([-1,1],repeat=len(D)):
        signs=np.asarray(signs); which=np.all(s==signs,axis=1)
        vol=volumes(m,signs); mass=which.mean(); v+=mass*vol
        probs.append(dict(motif=NAMES[m],k=k,orientation=''.join('+' if z>0 else '-' for z in signs),probability=mass,
                          intrinsic=' '.join(f'{x:.12g}' for x in vol)))
        if which.any(): groups.append((g[which],h[which],projectors(signs[:,None]*D)))
    def loss(t):
        return sum(distances(x-t*y,ps).sum() for x,y,ps in groups)/(n*q)
    opt=minimize_scalar(loss,bracket=(0.,1.),tol=2e-6)
    alpha=opt.fun
    assert alpha<=loss(0)+1e-8 and np.isclose(v.sum(),1) and min(v)>-1e-9
    out=[]
    for N in NS:
        f=cdf(v,N); assert (np.diff(f)>-1e-9).all()
        out.append(dict(motif=NAMES[m],k=k,N=N,q0=q,alpha=alpha,t=opt.x,at_zero=loss(0),
                        phase_transition=alpha*N*q,independent_votes=np.flatnonzero(f>=.5)[0],mass_infinite=max(0.,1-f[-1])))
    return out,probs
if __name__=='__main__':
    rng=np.random.default_rng(7); x=rng.normal(size=(25,3))
    assert np.allclose(distances(x,projectors(np.eye(3))),np.square(np.minimum(x,0)).sum(1))
    assert np.allclose(cdf(np.array([.5,.5]),2),[0,.5,1])
    for m,exact in [(0,11/16),(1,5/8)]:
        v=np.mean([volumes(m,np.array(s)) for s in product([-1,1],repeat=3)],axis=0)
        assert np.isclose(1-v@np.arange(3)/2,exact)
        rows,_=theory(m,0,80000,True);assert abs(rows[0]['alpha']-exact)<.01
    print('D prediction check PASS',flush=True)
    allrows=[];allprobs=[]
    for m,k in product(range(3),KS):
        rows,probs=theory(m,k);allrows.extend(rows);allprobs.extend(probs)
    pd.DataFrame(allrows).to_csv(ROOT/'results/d_predictions.csv',index=False)
    pd.DataFrame(allprobs).to_csv(ROOT/'results/d_orientations.csv',index=False)

