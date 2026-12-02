"""Finite-design LP onset. Run single-thread BLAS, pinned to the assigned cores."""
from pathlib import Path
import argparse, csv, math, os, time, warnings
import numpy as np
from scipy.linalg import helmert, solve, cho_factor, cho_solve, qr, LinAlgWarning
from scipy.optimize import linprog, OptimizeWarning
from scipy.special import expit
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
EDGES = [[(0,1),(1,2),(2,0)],[(0,1),(1,2),(1,2)],[(0,1),(1,2),(2,3),(3,0)]]
KS = [0,.5,1,2,4]
NS = [16,64,256]
NAMES = ['triangle','double_path','cycle4']
def contrasts(m):
    edges=EDGES[m]
    H=helmert(1+max(max(e) for e in edges)).T
    return np.array([H[a]-H[b] for a,b in edges])
def compressed(m, sig):
    # Equalities span each SCC; cover relations suffice for its quotient DAG.
    D=contrasts(m)
    R=sig[:,None]*D
    if m==1:
        if sig[1]!=sig[2]:
            return D[1:2], R[:1]
        return D[:0],R[:2]
    if abs(sig.sum())==len(sig):
        return D[:-1],R[:0]
    if abs(sig.sum())==len(sig)-2:
        return D[:0],R[sig==np.sign(sig.sum())]
    return D[:0],R
def make(m,N,k,rep,dev=False):
    rng=np.random.default_rng([51994 if dev else 51004,m,N,KS.index(k),rep])
    D=contrasts(m)
    q=N*D.shape[1]
    G=rng.standard_normal((N,D.shape[1],q))
    sig=np.where(rng.random((N,len(D)))<expit(k*(G[:,:,0]@D.T)),1,-1)
    E,I=[],[]
    for signs in product([-1,1],repeat=len(D)):
        which=np.all(sig==signs,axis=1)
        if not which.any(): continue
        er,ir=compressed(m,np.asarray(signs))
        if len(er): E.append((er@G[which]).reshape(-1,q))
        if len(ir): I.append((ir@G[which]).reshape(-1,q))
    E=np.vstack(E) if E else np.empty((0,q))
    I=np.vstack(I) if I else np.empty((0,q))
    return q,E,I,(sig[:,:,None]*(D@G)).reshape(-1,q) if dev else None

def direct(A,d):
    X=A[:,:d]
    # An exact scale normalization excludes a null direction.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        z=linprog(np.zeros(d),A_ub=-X,b_ub=np.zeros(len(X)),A_eq=X.sum(0)[None,:],
                  b_eq=[1.],bounds=(None,None),method='highs',options={'threads':1})
    if z.status not in (0,2):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',OptimizeWarning)
            z=linprog(np.zeros(d),A_ub=-X,b_ub=np.zeros(len(X)),
                      A_eq=X.sum(0)[None,:],b_eq=[1.],bounds=(None,None),
                      method='highs-ipm',options={'threads':1,'presolve':False})
    if z.status not in (0,2): raise ArithmeticError(z.message)
    return z.status==0

def fraction(pos, delta):
    neg=delta<0
    return min(1.,.995*np.min(-pos[neg]/delta[neg])) if neg.any() else 1.
def lp(Q):
    from lp_certificate import certified
    cert=certified(Q)
    if cert is not None: return cert
    # Box LP: maximize 1'y subject to Q'y=0, 0<=y<=1.
    # Gordan certificates permit termination before a full optimum is reached.
    n,d=Q.shape
    y=np.full(n,.5)
    z=np.ones(n); s=np.ones(n); x=np.zeros(d)
    for it in range(60):
        margin=Q@x
        if margin.min()>1e-8*max(1.,abs(margin).max()): return True
        candidate=y-Q@(Q.T@y)
        if candidate.min()>1e-8*max(1.,abs(candidate).max()): return False
        gap=(y@z+(1-y)@s)/(2*n)
        W=1/(z/y+s/(1-y))
        try:
            chol=cho_factor(Q.T@(W[:,None]*Q),check_finite=False)
        except np.linalg.LinAlgError: break
        rp=-Q.T@y
        rd=1-margin+z-s
        def step(cl,cu):
            b=W*(rd+cl/y-cu/(1-y))
            dx=cho_solve(chol,Q.T@b-rp,check_finite=False)
            dy=b-W*(Q@dx)
            return dx,dy,(cl-z*dy)/y,(cu+s*dy)/(1-y)
        dx,dy,dz,ds=step(-y*z,-(1-y)*s)
        ap=min(fraction(y,dy),fraction(1-y,-dy))
        ad=min(fraction(z,dz),fraction(s,ds))
        mu=((y+ap*dy)@(z+ad*dz)+(1-y-ap*dy)@(s+ad*ds))/(2*n)
        target=min(1.,max(0.,mu/gap))**3*gap
        dx,dy,dz,ds=step(target-y*z-dy*dz,target-(1-y)*s+dy*ds)
        ap=min(fraction(y,dy),fraction(1-y,-dy))
        ad=min(fraction(z,dz),fraction(s,ds))
        x+=ad*dx; y+=ap*dy; z+=ad*dz; s+=ad*ds
        if min(y.min(),(1-y).min(),z.min(),s.min())<=1e-15: break
    # Numerically ambiguous interior solve: original LP on an orthonormal basis.
    return direct(Q,d)

def measure(m,N,k,rep,dev=False):
    q,E,I,raw=make(m,N,k,rep,dev)
    r=len(E)
    if len(I)==0: return q+1
    # Eliminate the independent forced equalities on the first r coordinates.
    if r:
        with warnings.catch_warnings():
            warnings.simplefilter('error',LinAlgWarning)
            C=I[:,r:]-I[:,:r]@solve(E[:,:r],E[:,r:],check_finite=False)
    else: C=I
    # Householder QR preserves the entire nested flag. Build only as far as needed.
    guess=[.68,.63,.66][m]/(1+.11*k+.065*k*k)
    h=min(q,max(r+1,int(q*guess+3.5*np.sqrt(q))))
    basis=qr(C[:,:h-r],mode='economic',check_finite=False)[0]
    def check(d):
        nonlocal h,basis
        if d<=r: return False
        if d==q: return True
        if d>h:
            h=min(q,d+int(2*np.sqrt(q)))
            basis=qr(C[:,:h-r],mode='economic',check_finite=False)[0]
        return lp(basis[:,:d-r])
    start=int(np.clip(np.rint(q*guess),r+1,q))
    passed=check(start)
    lo,hi=(r,start) if passed else (start,q)
    size=max(2,int(np.rint(.6*np.sqrt(q))))
    while hi-lo>1:
        if passed:
            d=max(lo,hi-size)
            if d==lo or not check(d): lo=d; break
            hi=d
        else:
            d=min(hi,lo+size)
            if d==hi or check(d): hi=d; break
            lo=d
        size*=2
    while hi-lo>1:
        d=(lo+hi)//2
        if check(d): hi=d
        else: lo=d
    if dev and q<=56:
        for d in range(1,q+1):
            assert direct(raw,d)==(d>=hi),(m,N,k,rep,d,hi)
    return hi
def shard(job):
    m,N,k,start=job
    (ROOT/'tmp').mkdir(exist_ok=True)
    path=ROOT/'tmp'/f'd_{m}_{N}_{KS.index(k)}_{start:03d}.csv'
    if path.exists(): return
    rows=[]
    for rep in range(start,start+5):
        t=time.process_time()
        val=measure(m,N,k,rep)
        rows.append([NAMES[m],N,k,rep,val,time.process_time()-t])
    tmp=path.with_suffix('.part')
    with tmp.open('w',newline='') as f: csv.writer(f).writerows(rows)
    tmp.replace(path)
def check():
    for m,N,k,rep in product(range(3),[2,5,10],[0,2,4],range(2)):
        val=measure(m,N,k,rep,True)
        if val>N*contrasts(m).shape[1]:
            q,E,I,raw=make(m,N,k,rep,True)
            assert not direct(raw,q)
    for m in range(3):
        t=time.process_time()
        val=measure(m,256,2,997,True)
        print('dev large',m,val,'cpu',time.process_time()-t,flush=True)
    print('PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['check','run']);p.add_argument('--workers',type=int,default=7)
    args=p.parse_args()
    with threadpool_limits(1):
        if args.phase=='check': check()
        else:
            jobs=list(product(range(3),NS,KS,range(0,400,5)))
            # Interleave sizes and motifs so a checkpoint always represents all conditions.
            jobs.sort(key=lambda j:(j[3],j[1],j[0],j[2]))
            with ProcessPoolExecutor(args.workers) as pool:
                for i,_ in enumerate(pool.map(shard,jobs,chunksize=1),1):
                    if i%45==0: print(i,'/',len(jobs),flush=True)

