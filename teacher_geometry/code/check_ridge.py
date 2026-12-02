import json
from itertools import product
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, roots_hermitenorm
from check_soft import OUT, GRAPHS

X = np.array([[0,0],[1,.2],[-.3,.9],[.4,-1.]])
beta = np.array([1.,-.5])
z,wt = roots_hermitenorm(70)
test = np.sqrt(2)*np.stack(np.meshgrid(z,z,indexing="ij"),axis=-1).reshape(-1,2)
weight = np.outer(wt,wt).ravel()/(2*np.pi)
ptest = expit(test@beta)
T = test.T @ ((weight*ptest*(1-ptest))[:,None]*test)
U = np.einsum("n,ni,nj,nk->ijk",weight*ptest*(1-ptest)*(1-2*ptest),test,test,test)
signs = np.array(list(product([-1,1],repeat=4)))

def prediction(A,p,eps):
    m = len(p)
    H = A.T@((p*(1-p))[:,None]*A)/m
    C = np.einsum("n,ni,nj,nk->ijk",p*(1-p)*(1-2*p)/m,A,A,A)
    slope = -np.linalg.solve(H,beta)
    v = np.linalg.solve(H,(eps@A).T/m).T
    u = -.5*np.linalg.solve(H,np.einsum("ijk,nj,nk->ni",C,v,v).T).T
    hdot = np.eye(2)+np.einsum("ijk,k->ij",C,slope)
    vdot = -np.linalg.solve(H,hdot@v.T).T
    bias = u@(T@slope)
    var1 = .5*np.einsum("ijk,i,nj,nk->n",U,slope,v,v)
    var2 = np.einsum("ni,ij,nj->n",vdot,T,v)
    return max(0.,-(bias+var1+var2).mean()/(slope@T@slope))

def actual_optimum(A,p,eps,t,probs):
    y = p+t*eps
    m,d = A.shape
    def derivative(lam):
        w = np.broadcast_to(beta,(len(eps),d)).copy()
        for _ in range(30):
            u = expit(w @ A.T)
            H = np.einsum("ei,ne,ej->nij",A,u*(1-u),A)/m+lam*np.eye(d)
            grad = (u-y)@A/m+lam*w
            step = np.linalg.solve(H,grad[...,None])[...,0]
            w -= step
            if np.max(abs(step))<2e-13:
                break
        if np.max(abs(grad))>1e-10:
            raise ValueError("ridge convergence")
        wprime = -np.linalg.solve(H,w[...,None])[...,0]
        test_grad = ((expit(w @ test.T)-ptest)*weight) @ test
        return probs@np.sum(test_grad*wprime,axis=1)
    if derivative(0)>=0:
        return 0.
    return brentq(derivative,0,1,xtol=5e-15)

def main():
    rng = np.random.default_rng(33811)
    rows=[]
    for name,edges in GRAPHS.items():
        A = np.array([X[i]-X[j] for i,j in edges])
        p = expit(A@beta)
        eps = signs*(p*(1-p))
        forecast = prediction(A,p,eps)
        print(name,"coefficient before nonlinear fit",forecast,flush=True)
        mc = rng.integers(0,len(eps),size=16384)
        freq = np.bincount(np.r_[mc,15-mc],minlength=16)/32768
        for t in [.05,.10]:
            ref = actual_optimum(A,p,eps,t,np.full(16,1/16))/t**2
            sim = actual_optimum(A,p,eps,t,freq)/t**2
            rows.append(dict(graph=name,t=t,pred=forecast,reference=ref,mc=sim))
    print(rows)
    (OUT/"ridge.json").write_text(json.dumps(rows,indent=2))

if __name__=="__main__":
    main()
