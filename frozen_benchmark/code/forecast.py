"""Pre-label forecast. Opens calibration outcomes, training-node features and reference scores only."""
from datetime import datetime, timezone
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
from scipy.special import expit, softmax

from conditions import array,training,budget_idx
from design import D,GRID,FAMILIES,PROTOCOLS,RIDGES,NEW,edges,addresses,blocks
from fit import geometry

GRID=np.array(GRID)
KEYS=("rank","pairs","nodes","connectivity_margin","han_reference_fisher","local_fisher")
MAIN=("4C3","C12")
OUT=Path("data/forecast")
V="raw"

def median(x,axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.nanmedian(x,axis=axis)


def ref_info(X,lp):
    weights=softmax(lp,axis=1)
    mean=np.sum(weights[:,:,None]*X,axis=1,keepdims=True)
    return ((X-mean)*np.sqrt(weights[:,:,None]/len(X))).reshape(-1,X.shape[-1])


def reference_features(seed):
    Z=array(f"{V}_{seed}_cal.npy")
    t=array("cal_teacher.npy")
    idx=np.arange(96)
    A,a,b=training(V,seed,idx,"2C6")
    z=(t[idx[:,None],a]-t[idx[:,None],b]).ravel()
    test=(Z[:,NEW[:,0]]-Z[:,NEW[:,1]]).reshape(-1,Z.shape[-1])
    ztest=(t[:,NEW[:,0]]-t[:,NEW[:,1]]).ravel()
    T=test*np.sqrt(expit(ztest)*expit(-ztest)/len(test))[:,None]
    coefs=[np.linalg.lstsq(A[:,:d],z,rcond=1e-12)[0] for d in GRID]
    residuals=[]
    for name,_ in blocks("cal"):
        with np.load(f"data/cal_fits/{name}_{seed}_2C6_raw.npz") as fits:
            residuals.append(json.loads(str(fits["residual_scale"])))
    scale={p:float(np.mean([r[p] for r in residuals])) for p in PROTOCOLS}
    return coefs,T,scale


def stats(name,idx,seed,family,coefs,T,scale_noise):
    """Finite-set Han Eq. 9 and curvature sandwich using only permitted covariates."""
    file=OUT/f"{name}_{seed}_{family}.npz"
    if file.exists():
        return np.load(file)
    A,a,b=training(V,seed,idx,family)
    X=array(f"{V}_{seed}_train.npy")[idx]
    ref=array("reference_train.npy")[idx]
    rootI=ref_info(X,ref)
    m=len(A)
    rootT=T
    i0=np.arange(m)
    factors=np.zeros((len(PROTOCOLS),len(RIDGES),len(GRID),4))
    counts=np.zeros((len(PROTOCOLS),4))
    coverage=np.zeros((2,len(GRID),3))
    for budget in (False,True):
        sub=budget_idx(seed,idx) if budget else i0
        M=A[sub]
        aa=(a+12*np.arange(len(idx))[:,None]).ravel()[sub]
        bb=(b+12*np.arange(len(idx))[:,None]).ravel()[sub]
        # Connectivity over all 12 vertices, including isolates in the reduced vote budget.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        graph=coo_matrix((np.ones(len(sub)),(aa,bb)),shape=(12*len(idx),)*2)
        ncomp,c=connected_components(graph,directed=False)
        q=len(c)-ncomp
        reach=np.sum(np.bincount(c)*(np.bincount(c)-1))/(len(idx)*12*11)
        gap=np.abs(ref.ravel()[aa]-ref.ravel()[bb]).mean()
        protocols=[(i,p) for i,p in enumerate(PROTOCOLS) if (p=="raw8_budget")==budget]
        for i,_ in protocols:
            counts[i]=[q,len(sub),len(np.unique(np.r_[aa,bb])),reach]
        for j,d in enumerate(GRID):
            u,s,vt=geometry(M[:,:d])
            projected=rootI[:,:d]@vt.T
            han=4*len(sub)*np.sum((projected/s)**2)
            ref_trace=np.sum(rootI[:,:d]**2)
            covered=np.sum(projected**2)
            coverage[int(budget),j]=[len(s),ref_trace,max(0.,1.-covered/ref_trace) if ref_trace else 0.]
            eta=M[:,:d]@coefs[j]
            F=np.maximum(expit(eta)*expit(-eta),1e-9)
            # Weighted SVD diagonalizes H in its identifiable subspace.
            uf,sf,vf=geometry(M[:,:d]*np.sqrt(F[:,None]/len(sub)))
            Tp=rootT[:,:d]@vf.T
            for k,lam in enumerate(RIDGES):
                # A H+ T^(1/2) / m. Covariance is diagonal for independent votes.
                transport=(uf*(sf/(sf**2+lam)))@Tp.T
                leverage=np.sum(transport**2,axis=1)/(len(sub)*F)
                for i,p in protocols:
                    if p=="oracle":
                        var=0.
                    elif p=="flip2":
                        # For exactly two flips among twelve ranks, indicators have negative covariance.
                        sign=np.where(eta>=0,1.,-1.)
                        h=transport*sign[:,None]/np.sqrt(len(sub)*F[:,None])
                        h=h.reshape(len(idx),12,-1)
                        var=.5*.36*(2/12)*(1-2/12)*(12*np.sum(h*h)-np.sum(h.sum(1)**2))/11
                    else:
                        scale=.36 if p=="smooth" else .125 if p.startswith("raw8") else 1.
                        var=.5*scale*scale_noise[p]*np.sum(F*leverage)
                    factors[i,k,j]=[reach,gap,han,var]
    with file.open("wb") as f:
        np.savez(f,factors=factors,counts=counts,coverage=coverage)
    return np.load(file)


def curve_interp(values,axis,target):
    good=np.isfinite(values)
    if not good.any():
        return np.full_like(target,np.nan,dtype=float)
    return np.interp(target,axis[good],values[good])


def calibrated_factor(x,y,xb):
    x,y=x.ravel(),y.ravel()
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<2:
        return np.full(len(xb),np.nan)
    x,y=x[good],y[good]
    dx=x-x.mean()
    slope=max(0.,dx@(y-y.mean())/max(dx@dx,1e-30))
    return y.mean()+slope*(xb-x.mean())


def regressors(n,factors):
    d=GRID/n
    conn,margin=factors[:,0],factors[:,1]
    return np.column_stack([np.ones(len(d)),d,d*d,conn,margin,conn*d,margin*d])


def prediction(cal,b,i,k):
    y=np.stack([c["risk"][i,k] for c in cal])
    f=np.stack([c["factors"][i,k] for c in cal])
    FB=b["factors"][i,k]
    N=b["counts"][i]
    predictions={}
    for h,key in enumerate(KEYS[:3]):
        predictions[key]=median(np.stack([curve_interp(z,GRID/c["counts"][i,h],GRID/N[h]) for c,z in zip(cal,y)]),axis=0)
    design=np.concatenate([regressors(c["counts"][i,1],v) for c,v in zip(cal,f)])
    good=np.isfinite(y.ravel())
    if good.any():
        coef=np.linalg.lstsq(design[good],y.ravel()[good],rcond=1e-12)[0]
        predictions["connectivity_margin"]=regressors(N[1],FB)@coef
    else:
        predictions["connectivity_margin"]=np.full(len(GRID),np.nan)
    predictions["han_reference_fisher"]=calibrated_factor(f[:,:,2],y,FB[:,2])
    bias=np.stack([c["risk"][0,k] for c in cal])
    predictions["local_fisher"]=median(bias,axis=0)+calibrated_factor(f[:,:,3],y-bias,FB[:,3])
    return predictions


def record(curve,shoulder_q,noise):
    left,right=[int(np.argmin(abs(GRID-h*shoulder_q))) for h in (.7,1.4)]
    peak=None
    if right>left+1 and np.isfinite(curve[[left,right]]).all() and np.isfinite(curve[left+1:right]).all():
        j=left+1+np.argmax(curve[left+1:right])
        if min(curve[j]-curve[left],curve[j]-curve[right])>=max(.02,noise):
            peak=int(GRID[j])
    v=curve[GRID.tolist().index(240)]-curve[GRID.tolist().index(224)]
    return dict(peak=peak,predicted_delta=float(v) if np.isfinite(v) else None,
                sign=int(np.sign(v)) if np.isfinite(v) else None,
                available=bool(np.isfinite(curve).all()),curve=[float(x) if np.isfinite(x) else None for x in curve])


def post_label_rules():
    """Calibrate transitions using only 2C6. Applying these rules requires labels."""
    observations={}
    for name,idx,seed,family in addresses("cal"):
        with np.load(f"data/cal_fits/{name}_{seed}_2C6_raw.npz") as z:
            for protocol in ("raw8","hard"):
                i=PROTOCOLS.index(protocol)
                measured=z["same_new"][i,1].mean(-1)
                peak=record(measured,10*len(idx),0.)["peak"]
                sep=z["separation"][i]
                for kind,active in [("recession",sep!=0),("full",sep==2)]:
                    hits=np.flatnonzero(active)
                    tr=int(GRID[hits[0]]) if len(hits) else None
                    key=f"{protocol}_{kind}_{'present' if tr is not None else 'absent'}"
                    observations.setdefault(key,[]).append((peak,tr))
    rules={}
    for key,samples in observations.items():
        peaks=[v for v,t in samples if v is not None]
        ratios=[v/t for v,t in samples if v is not None and t is not None]
        rules[key]=dict(n=len(samples),peak_rate=len(peaks)/len(samples),
                        scale=float(np.median(ratios)) if ratios else None,
                        median_peak=int(np.median(peaks)) if peaks else None)
    return rules


def graph_predictions(records):
    groups=defaultdict(list)
    for row in records:
        groups[row["family"],row["protocol"],row["ridge"],row["rule"]].append(row)
    predictions=[]
    for (family,protocol,ridge,rule),rows in groups.items():
        present=[r["peak"] for r in rows if r["available"] and r["peak"] is not None]
        absent=sum(r["available"] and r["peak"] is None for r in rows)
        half=len(rows)/2
        state="present" if len(present)>half else "absent" if absent>half else "abstain"
        predictions.append(dict(family=family,protocol=protocol,ridge=ridge,rule=rule,state=state,
                                peak=float(np.median(present)) if state=="present" else None,
                                present=len(present),absent=absent,abstained=len(rows)-len(present)-absent))
    return predictions


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    refs=[reference_features(s) for s in range(3)]
    cal=[]
    for name,idx,seed,family in addresses("cal"):
        s=stats(name,idx,seed,family,*refs[seed])
        data=np.load(f"data/cal_fits/{name}_{seed}_{family}_raw.npz")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            risk=np.nanmean(data["same_new"],axis=-1)
        cal.append(dict(factors=s["factors"],counts=s["counts"],risk=risk,block=name))
    all_records=[]
    coverage_rows=[]
    for name,idx,seed,family in addresses("heldout"):
        s=stats(name,idx,seed,family,*refs[seed])
        for budget in (0,1):
            for j,d in enumerate(GRID):
                rank,tr,miss=s["coverage"][budget,j]
                coverage_rows.append([name,seed,family,budget,d,int(rank),tr,miss])
        for i,p in enumerate(PROTOCOLS):
            for k,lam in enumerate(RIDGES):
                preds=prediction(cal,s,i,k)
                # Calibration-only uncertainty from the variation of measured peak-to-shoulder differences.
                byblock={}
                for c in cal:
                    q=c["counts"][i,0]
                    lo,pk,hi=(int(np.argmin(abs(GRID-h*q))) for h in [.7,1.,1.4])
                    z=c["risk"][i,k]
                    byblock.setdefault(c["block"],[]).append(min(z[pk]-z[lo],z[pk]-z[hi]))
                vals=np.asarray([median(z) for z in byblock.values()])
                noise=1.96*1.4826*median(abs(vals-median(vals)))/np.sqrt(len(vals))
                for rule,curve in preds.items():
                    # For count-only baselines infer shoulder scale using calibration data alone.
                    h=1 if rule=="pairs" else 2
                    center=s["counts"][i,0]
                    if rule in ("pairs","nodes"):
                        center=s["counts"][i,h]*median([c["counts"][i,0]/c["counts"][i,h] for c in cal])
                    all_records.append(dict(block=name,seed=seed,family=family,protocol=p,ridge=lam,rule=rule,
                                            **record(curve,center,noise if np.isfinite(noise) else .02)))
    now=datetime.now(timezone.utc)
    forecast_record=Path("results/predictions.json")
    coverage_file=Path("results/han_coverage.csv")
    with coverage_file.open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["block","seed","family","reduced_budget","d","design_rank","reference_trace","outside_design_fraction"])
        w.writerows(coverage_rows)
    forecast_record.write_text(json.dumps(dict(utc=now.isoformat(),grid=GRID.tolist(),records=all_records,
                                    graph_predictions=graph_predictions(all_records),
                                    post_label_calibration=post_label_rules()),
                               allow_nan=False,separators=(",",":")))
    print(forecast_record,hashlib.sha256(forecast_record.read_bytes()).hexdigest(),flush=True)

if __name__=="__main__":
    main()

