import json
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from scipy.special import expit, roots_legendre
from scipy.stats import ks_2samp

OUT = Path(__file__).resolve().parents[1] / "results"
GRAPHS = {"cycle": [(0,1),(1,2),(2,3),(3,0)],
          "tail": [(0,1),(1,2),(2,0),(2,3)]}
KAPPA = 1.4
N = 16000

def contrasts(edges, n):
    eye = np.eye(n)
    return np.array([eye[i] - eye[j] for i,j in edges]) @ helmert(n).T

points, mass = roots_legendre(120)
g = 5*(points+1)
mass = 5*mass*np.sqrt(2/np.pi)*np.exp(-g*g/2)

def alignment(k):
    return 2*k*np.dot(mass, expit(np.sqrt(2)*k*g)*expit(-np.sqrt(2)*k*g))

def risk(norm, first, k=KAPPA):
    norm = np.atleast_1d(norm)
    result = norm/np.sqrt(np.pi) - alignment(k)*first
    for start in range(0,len(norm),5000):
        idx = slice(start,start+5000)
        correction = np.logaddexp(0, -np.sqrt(2)*norm[idx,None]*g)
        result[idx] += correction @ mass
    return result

def bt_coordinates(A, y):
    # Each column frame has already been orthonormalized in contrast space.
    b = np.zeros((len(y),A.shape[-1]))
    for _ in range(18):
        p = expit((A @ b[...,None])[...,0])
        grad = np.einsum("nmk,nm->nk", A,p-y)
        H = A.swapaxes(1,2) @ ((p*(1-p))[...,None]*A)
        step = np.linalg.solve(H,grad[...,None])[...,0]
        b -= step
        if np.max(np.abs(step)) < 2e-12:
            break
    if np.max(np.abs(grad)) > 1e-9:
        raise ValueError("BT convergence")
    return b

def direct(D, d, n, rng, oracle=False):
    q = D.shape[1]
    G = rng.normal(size=(n,q,d))
    p = expit(KAPPA*(G[:,:,0] @ D.T))
    y = p if oracle else .2+.6*(rng.random(p.shape)<p)
    Q = np.linalg.qr(G,mode="reduced")[0] if d<q else np.broadcast_to(np.eye(q),(n,q,q))
    a = (Q @ bt_coordinates(D @ Q,y)[...,None])
    w = (np.linalg.pinv(G) @ a)[...,0]
    return w

def law(D, d, n, rng):
    q = D.shape[1]
    h = rng.normal(size=(n,q))
    p = expit(KAPPA*h @ D.T)
    y = .2+.6*(rng.random(p.shape)<p)
    r = np.linalg.norm(h,axis=1)
    e = h/r[:,None]
    v = e.copy()
    v[:,0] += np.where(v[:,0]>=0,1.,-1.)
    v /= np.linalg.norm(v,axis=1)[:,None]
    E = (np.eye(q)-2*v[:,:,None]*v[:,None,:])[:,:,1:]
    if d<q and d>1:
        E = E @ np.linalg.qr(rng.normal(size=(n,q-1,d-1)),mode="reduced")[0]
    if d==1:
        E = E[:,:,:0]
    frame = np.concatenate((e[...,None],E),axis=2)
    b = bt_coordinates(D @ frame,y)
    length = np.linalg.norm(b[:,1:],axis=1)/np.sqrt(rng.chisquare(abs(q-d)+1,n))
    s = b[:,0]-length*rng.normal(size=n)
    den = r*r+(rng.chisquare(d-q,n) if d>q else 0)
    return risk(np.sqrt(length**2+s**2/den),r*s/den)

def main():
    rows, validation = [], []
    rngfit, rnglaw, rngtest = [np.random.default_rng(s) for s in (1261,1262,1263)]
    for name,edges in GRAPHS.items():
        D = contrasts(edges,4)
        for d in [1,2,3,4,6]:
            w = direct(D,d,N,rngfit)
            observed = risk(np.linalg.norm(w,axis=1), w[:,0])
            forecast = law(D,d,N,rnglaw)
            quant = lambda arr: np.quantile(arr,[.5,.9])
            ks = ks_2samp((np.rint(observed*1e9)/1e9),(np.rint(forecast*1e9)/1e9)).statistic
            rows.append(dict(graph=name,d=d,ks=ks,obs=quant(observed).tolist(),
                             pred=quant(forecast).tolist(),relative=max(abs(quant(observed)/quant(forecast)-1))))
            x = rngtest.normal(scale=np.sqrt(2),size=(150000,d))
            pred = x@w[0]
            loss = np.logaddexp(0,pred)-expit(KAPPA*x[:,0])*pred
            error = abs(loss.mean()-observed[0])
            se = loss.std(ddof=1)/np.sqrt(len(x))
            validation.append([float(error),float(se),bool(error<=4*se+.001)])
    D = contrasts(GRAPHS["cycle"],4)
    e = np.array([1.,2.,-1.])
    r = np.linalg.norm(e)
    e /= r
    y = np.array([[.8,.2,.2,.8]])
    a = bt_coordinates(D[None],y)[0]
    length = np.linalg.norm(a-e*(a@e))
    constant = np.sqrt(2)/np.pi*length*(mass@np.sqrt(1+(g/r)**2))
    n = 160000
    G = np.concatenate((np.broadcast_to((r*e)[None,:,None],(n,3,1)),
                        rngfit.normal(size=(n,3,2))),axis=2)
    w = np.linalg.solve(G,np.broadcast_to(a[None,:,None],(n,3,1)))[...,0]
    nll = risk(np.linalg.norm(w,axis=1),w[:,0])
    tails = {x:float(x*np.mean(nll>x)) for x in (40,80)}
    oracle = []
    for d in (1,2,3):
        w = direct(D,d,100,rngfit,True)
        w[:,0] -= KAPPA
        oracle.append(float(np.max(abs(w))))
    out = dict(rows=rows, test_pair=validation,tail_constant=constant,tails=tails,oracle=oracle)
    print(json.dumps(out,indent=2))
    (OUT/"soft.json").write_text(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
