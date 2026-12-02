import json
from itertools import product
import numpy as np
from scipy.optimize import brentq, linprog, minimize_scalar
from scipy.special import expit
from check_soft import OUT, contrasts, risk, alignment

GRAPHS = {"triangle":[(0,1),(1,2),(2,0)], "double_path":[(0,1),(0,1),(1,2)]}
BLOCKS = 40

def make_cones(D, signs, g, h):
    groups = []
    for s in product([-1,1],repeat=3):
        idx = np.all(signs==s,axis=1)
        if not idx.any():
            continue
        A = np.array(s)[:,None]*D
        perpendicular = np.stack([-A[:,1],A[:,0]],axis=1)
        rays = np.concatenate([perpendicular,-perpendicular])
        rays = rays[np.min(rays @ A.T,axis=1)>-1e-9]
        rays /= np.linalg.norm(rays,axis=1,keepdims=True)
        groups.append((A,rays,g[idx],h[idx]))
    return groups

def distance(groups,t):
    total,n = 0.,0
    for A,rays,g,h in groups:
        x = g-t*h
        d2 = (x*x).sum(axis=1)
        if len(rays):
            d2 -= np.maximum(0,np.max(x @ rays.T,axis=1))**2
        d2[np.all(x @ A.T>=0,axis=1)] = 0
        total += np.maximum(0,d2).sum()
        n += len(x)
    return total/n

def transition(D,k,rng):
    n = 160000
    h,g = rng.normal(size=(2,n,2))
    s = 2*(rng.random((n,3))<expit(k*h @ D.T))-1
    groups = make_cones(D,s,g,h)
    opt = minimize_scalar(lambda t:distance(groups,t),bracket=(0,1),tol=1e-8)
    return opt.fun/2, opt.x, distance(groups,0)/2

def hit(A,d):
    A = A[:,:d]
    sol = linprog(-A.sum(axis=0),A_ub=-A,b_ub=np.zeros(len(A)),
                  bounds=(-1,1),method="highs")
    if not sol.success:
        raise RuntimeError(sol.message)
    return -sol.fun>1e-6

def empirical(D,k,rng):
    q = 2*BLOCKS
    G = rng.normal(size=(BLOCKS,2,q))
    X = D @ G
    s = 2*(rng.random((BLOCKS,3))<expit(k*X[:,:,0]))-1
    A = (s[:,:,None]*X).reshape(-1,q)
    # At full rank a nontrivial motif cone is equivalent to recession.
    if not hit(A,q):
        return q+1
    lo,hi = 0,q
    while hi-lo>1:
        mid = (lo+hi)//2
        if hit(A,mid):
            hi=mid
        else:
            lo=mid
    return hi

def main():
    rows = []
    rngpred, rngfit = np.random.default_rng(98011),np.random.default_rng(98012)
    for name,edges in GRAPHS.items():
        D = contrasts(edges,3)
        for k in [0,2]:
            boundary,t,uncoupled = transition(D,k,rngpred)
            onsets = np.array([empirical(D,k,rngfit) for _ in range(80)])
            q = 2*BLOCKS
            lo,hi = int(np.floor(q*(boundary-.12))),int(np.ceil(q*(boundary+.12)))
            row = dict(motif=name,k=k,threshold=boundary,t=t,independent=uncoupled,
                       median=np.median(onsets)/q,lo=lo,hi=hi,Flo=np.mean(onsets<=lo),
                       Fhi=np.mean(onsets<=hi),onsets=onsets.tolist())
            print({a:b for a,b in row.items() if a!="onsets"},flush=True)
            rows.append(row)
    coeffs = []
    for d in [1,2]:
        b = np.sqrt(d)
        limit = 1/(np.sqrt(np.pi)*b)-alignment(2)/b**2
        coeff = []
        for log_inverse in [120,240]:
            norm = brentq(lambda r:np.log(r/b)-log_inverse+np.logaddexp(0,b*r),
                          1e-8,2*log_inverse)
            coeff.append(float(risk(norm,norm/b,2)[0]/log_inverse))
        coeffs.append(dict(d=d,limit=limit,observed=coeff))
    print(coeffs)
    (OUT/"hard.json").write_text(json.dumps(dict(rows=rows,coefficient=coeffs),indent=2))

if __name__=="__main__":
    main()
