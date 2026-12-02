"""Ridgeless soft-BT law, noise transfer, and a local ridge approximation."""
from itertools import product
import json
import numpy as np
from scipy.stats import chi2, kstest
from common import RESULTS,dump,estimate,graph,incidence,risk,write_csv

def soft_law():
    rng=np.random.default_rng(51031)
    B=graph("C8")
    y=.5+.2*np.cos(2*np.pi*np.arange(8)/8)
    _,s,vt=np.linalg.svd(B,full_matrices=False)
    V=vt[s>1e-10].T
    tab=estimate(B@V,y)
    records=[]
    raw=[]
    for d in [5,6,7,8,11]:
        df=abs(d-7)+1
        ratios=[]
        nll=[]
        for i in range(1200):
            X=rng.normal(size=(8,d))
            G=V.T@X
            w=estimate(B@X,y)
            if d<7:
                Q=np.linalg.qr(G,mode="reduced")[0]
                a=estimate(B@V@Q,y)
            else:
                a=tab
            ratio=float((a@a)/(w@w))
            value=risk(w)
            raw.append(dict(d=d,draw=i,energy=float(a@a),norm2=float(w@w),ratio=ratio,nll=value))
            ratios.append(ratio)
            nll.append(value)
        records.append(dict(d=d,df=df,ks=kstest(ratios,chi2(df).cdf).statistic,
            ratio_median=np.median(ratios),theory_median=chi2.median(df),
            risk_p10_p50_p90=np.quantile(nll,[.1,.5,.9])))
    write_csv(RESULTS/"soft_draws.csv",raw)
    return records

def noise():
    rng=np.random.default_rng(51032)
    B=graph("C8")
    U,s,Vt=np.linalg.svd(B,full_matrices=False)
    U,s=U[:,:7],s[:7]
    values={k:[] for k in product(["edge","node"],[1,8])}
    for i in range(4000):
        X=rng.normal(size=(8,16))
        transfer=np.linalg.pinv(Vt[:7]@X)@(U/s).T
        for name in ["edge","node"]:
            noise=rng.normal(size=(8,8))
            if name=="node":
                noise=B@noise
            for R in [1,8]:
                w=transfer@noise[:,:R].mean(axis=1)
                values[name,R].append(w@w)
    return [dict(noise=k,R=R,mean=np.mean(a),se=np.std(a,ddof=1)/np.sqrt(len(a)),
            exact=(np.sum(1/s**2) if k=="edge" else 7)/(8*R)) for (k,R),a in values.items()]

def local_ridge():
    B=incidence(4,[(0,1),(1,2),(2,3)])
    X=np.random.default_rng(51033).normal(size=(4,2))
    A=B@X
    out=[]
    for amp,lam in product([.02,.1],[.01,.1,1.]):
        H=A.T@A/(4*len(A))+lam*np.eye(2)
        L=np.linalg.solve(H,A.T)/len(A)
        # Test Hessian at zero is I/2 for independent Gaussian node differences.
        proxy=.25*amp**2*np.sum(L**2)
        exact=np.mean([risk(estimate(A,.5+amp*np.array(sign),lam))-np.log(2) for sign in product([-1,1],repeat=3)])
        out.append(dict(amplitude=amp,ridge=lam,trace=proxy,numerical=exact,relative=abs(proxy-exact)/exact))
    return out
def main():
    soft=soft_law()
    noises=noise()
    ridge=local_ridge()
    dump(RESULTS/"soft.json",dict(law=soft,noise=noises,ridge=ridge,
        check=dict(ks=bool(max(row["ks"] for row in soft)<=.06),
            noise=bool(max(abs(row["mean"]/row["exact"]-1) for row in noises)<.10),
            local=bool(max(row["relative"] for row in ridge if row["amplitude"]==.02)<.05))))
if __name__=="__main__":
    main()

