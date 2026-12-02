"""Personal heads, reference Fisher, calibration and peak definitions."""
from itertools import combinations
from collections import defaultdict
import numpy as np
from scipy.special import expit,softmax
from scipy.linalg import solve
from common import *
from graphs import graph
GRID=np.array([*range(1,49),56,64,80,96])
PROTOCOLS=("H","A","S")
MODES=("pure","residual")
def near(x):
    return int(GRID[np.argmin(abs(GRID-x))])
def edges(events,proto,temp):
    rows=[];ys=[]
    if proto=="S":
        for e in events:
            for i,j in combinations(range(len(e["ns"])),2):
                rows.append((e["ns"][i],e["ns"][j]))
                ys.append(np.clip(expit((e["s"][i]-e["s"][j])/temp),.01,.99))
    else:
        for e in events:
            for b in e["ns"]:
                if b!=e["w"]:
                    a=e["w"];rows.append((min(a,b),max(a,b)));ys.append(float(a<b))
        if proto=="A":
            vals=defaultdict(list)
            for edge,y in zip(rows,ys):vals[edge].append(y)
            rows=[k for k,v in vals.items() if len(v)>=2]
            ys=[np.mean(vals[k]) for k in rows]
    return rows,np.array(ys,dtype=float)
def oriented(rows,y):
    return [e if v==1 else e[::-1] for e,v in zip(rows,y)]
def matrix(Z,rows):
    a,b=np.asarray(rows,dtype=int).reshape(-1,2).T
    return Z[a]-Z[b]
def ce(z,y):
    return np.logaddexp(0.,-z)*y+np.logaddexp(0.,z)*(1-y)
def accuracy(z,y):
    return ((z>0)==(y>.5)).astype(float)*(z!=0)+.5*(z==0)
def ridge(proto,y):
    return 1e-4 if proto=="H" or (proto=="A" and np.any((y==0)|(y==1))) else 0.
def geometry(A):
    U,s,V=np.linalg.svd(A,full_matrices=False)
    keep=s>s[0]*1e-10 if len(s) else np.zeros(0,bool)
    return U[:,keep],s[keep],V[keep]

def fit(A,y,offset,lam,geom=None,tol=8e-10):
    U,s,V=geometry(A) if geom is None else geom
    if not len(s):return np.zeros(A.shape[1]),0.
    # With ridge use orthonormal right-singular coordinates, whose penalty is isotropic.
    # With zero ridge use edge-space coordinates to stabilize the singular dimension.
    M=U*s if lam else U
    v=np.zeros(len(s))
    def loss(v):
        return ce(M@v+offset,y).mean()+lam*(v@v)/2
    for _ in range(100):
        z=M@v+offset
        p=expit(z)
        g=M.T@(p-y)/len(y)+lam*v
        err=np.linalg.norm(g)
        if err<tol:break
        H=(M.T*(p*expit(-z)))@M/len(y)
        H.flat[::len(v)+1]+=lam
        step=solve(H,g,assume_a="pos",check_finite=False)
        t=1.;val=loss(v)
        while t>1e-9 and loss(v-t*step)>val-1e-4*t*(g@step)+1e-15:
            t*=.5
        v-=t*step
    assert err<1e-7,("undertraining",err,A.shape)
    w=V.T@(v if lam else v/s)
    return w,float(err)

def bases(tag,train,dev):
    f=np.load(D/f"features_{tag}.npz");X=f["X"].astype(float);lp=f["lp"]
    ids=sorted({n for u in dev for e in train[u] for n in e["ns"]})
    ctr=X[ids].mean(0);scale=np.sqrt(np.mean((X[ids]-ctr)**2))
    ans=[]
    for seed in [81011,81012]:
        Q,T=np.linalg.qr(np.random.default_rng(seed).normal(size=(X.shape[1],96)),mode="reduced")
        Q*=np.sign(np.diag(T))
        assert np.max(abs(Q.T @ Q - np.eye(96)))<1e-12
        ans.append((X-ctr)@Q/scale)
    return ans,lp

def ref_root(Z,lp,events):
    out=[]
    for e in events:
        ns=e["ns"];p=softmax(lp[ns])
        out.extend((Z[ns]-p@Z[ns])*np.sqrt(p[:,None]/len(events)))
    return np.array(out)
def fisher(G,root,d,m):
    _,s,V=G
    return float(4*m*np.sum(((root[:,:d]@V.T)/s)**2)) if len(s) else 0.
def peak(vals):
    j=int(np.argmax(vals))
    if j in (0,len(GRID)-1):return None
    d=int(GRID[j]);l=min(j-1,int(np.argmin(abs(GRID-.7*d))));r=max(j+1,int(np.argmin(abs(GRID-1.4*d))))
    return d if min(vals[j]-vals[l],vals[j]-vals[r])>=.02 else None
def error(pred,obs):
    return 1. if pred is None or obs is None else abs(pred-obs)/obs

def context(tag):
    train=obj(D/"train.json");participants=obj(R/"participants.json")
    dev=[u["u"] for u in participants if u["group"]=="dev"]
    Z,lp=bases(tag,train,dev)
    ev=[e for u in dev for e in train[u]]
    dif=[abs(a-b) for e in ev for a,b in combinations(e["s"],2) if a!=b]
    temp=float(np.median(dif)) if dif else 1.
    pop={}
    for proto in PROTOCOLS:
        chunks=[edges(train[u],proto,temp) for u in dev]
        rows=[e for es,_ in chunks for e in es];y=np.concatenate([v for _,v in chunks])
        # Population aggregate can have no eligible per-user repeats. Fall back to
        # the frozen population hard-choice offset, with explicit provenance.
        if not rows:
            pop[proto]=pop["H"]
            continue
        pop[proto]=[fit(matrix(z,rows)[:,:32],y,0.,.01)[0] for z in Z]
    return train,participants,Z,lp,temp,pop

def curves(events,test,proto,Z,temp,pop):
    rows,y=edges(events,proto,temp);er,ey=edges(test,"H",temp)
    n=len(rows)
    if n < (2 if proto=="A" else 1):return None
    losses=np.zeros((2,len(GRID)));acc=losses.copy();maxgrad=0.
    for s,z in enumerate(Z):
        A=matrix(z,rows);E=matrix(z,er)
        base=A[:,:32]@pop[proto][s];evbase=E[:,:32]@pop[proto][s]
        for j,d in enumerate(GRID):
            ad=A[:,:d];G=geometry(ad)
            for k in range(2):
                w,gg=fit(ad,y,base if k else 0.,ridge(proto,y),G)
                maxgrad=max(maxgrad,gg)
                logits=E[:,:d]@w+(evbase if k else 0.)
                losses[k,j]+=ce(logits,ey).mean()/2
                acc[k,j]+=accuracy(logits,ey).mean()/2
    return losses,acc,maxgrad

