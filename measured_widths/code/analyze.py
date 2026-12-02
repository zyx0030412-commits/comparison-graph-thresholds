"""Score specified estimands and paired cluster resamples, then plot the measured widths."""
import csv
from collections import Counter
from pathlib import Path
import numpy as np
from calibrate import R, entries, errors, estimate, get, raw

BASE=["pairs","nodes","rank","const","log","pairs_cal","nodes_cal"]
METHOD=["iso","sigma","conditional","oracle"]
LAM=[1e-6,1e-4,1e-2]
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/replay"))
from compare_records import compare_frame

def hist_quant(h,order):
    vals=[(np.inf if t=="inf" else int(t),v) for t,v in h.items()]
    assert sum(n for _,n in vals)==127
    return np.repeat(*zip(*sorted(vals)))[order-1]
def vals(r,method,target,grid,rules):
    if method in ("const","log","pairs_cal","nodes_cal"):
        return estimate(raw(method,r),rules[target][method],grid).item()
    if method in ("sigma","conditional","oracle"):
        x=hist_quant(r["hist"][("sigma","conditional","oracle").index(method)],64)
    else:
        x={"iso":r["iso"],"pairs":r["m"],"rank":r["q"],"nodes":r["n"],"active":r["active"],"fixed12":12}[method]
    if target=="peak" and np.isfinite(x): return estimate(x,1,grid).item()
    return x
def quant(a,p):
    a=np.asarray(a,float)
    return np.quantile(a[np.isfinite(a)],p) if np.isfinite(a).any() else np.nan
def med(a): return np.median(a)
def as_t(x): return np.inf if x is None else x

def panel(ds,tag,subset,f,rows,rules,outputs):
    score,sens,diff,wide,dsum,check=outputs
    methods=METHOD+BASE+(["active","fixed12"] if ds=="multi" else [])
    units=sorted({r["unit"] for r in rows})
    if ds=="multi": units.sort(key=int)
    rowid={u:j for j,u in enumerate(units)}
    ids=np.array([rowid[r["unit"]] for r in rows])
    obs=np.array([as_t(r["t"]) for r in rows])
    pk=np.array([r["peaks"] for r in rows],float)
    if ds=="prism":
        perm=np.lexsort(([r["seed"] for r in rows],ids))
        shape=(len(units),2)
    else:
        perm=np.lexsort(([r["seed"] for r in rows],[r["block"] for r in rows],ids))
        shape=(len(units),12,3)
    def cube(values): return np.asarray(values)[perm].reshape(shape)
    axes=tuple(range(1,len(shape)))
    def aggregate(values): return np.median(cube(values),axis=axes)
    tunit=aggregate(obs)
    peaks=np.array([[next(r["peaks"][k] for r in rows if r["unit"]==u) for k in range(3)] for u in units],float)
    grid=np.array(f["grid"])
    itgrid=np.arange(1,grid.max()+1)
    sig={}
    common=dict(dataset=ds,tag=tag,subset=subset)
    check.append(dict(**common,units=len(units),draws=len(rows),rank_deficient_units=len({r["unit"] for r in rows if r["rank"]<r["q"]}),
                      rank_deficient_draws=sum(r["rank"]<r["q"] for r in rows),n_infinite=int(np.isinf(obs).sum()),
                      right_censored=sum(r["right_censored"] for r in rows),max_graph_rank=max(r["q"] for r in rows),
                      max_feature_rank=max(r["rank"] for r in rows),passed_native=sum(np.isfinite(peaks[:,1])),maxgrad=f["gradient_max"]))
    for met in methods:
        e1pred=np.array([vals(r,met,"t",itgrid,rules) for r in rows])
        e3pred=np.array([vals(r,met,"peak",grid,rules) for r in rows])
        err=errors(e1pred,obs)
        perpeak=aggregate(e3pred)
        errpk=errors(perpeak,peaks[:,1])
        err2=errors(obs,pk[:,1])
        score.append(dict(**common,method=met,e1=med(err),e2=med(err2),e3=med(errpk),mean_e3=np.mean(errpk),
                          median_pred_minus_t=quant(e1pred-obs,.5),median_t_minus_peak=quant(obs-pk[:,1],.5),
                          e2_aggregated=med(errors(tunit,peaks[:,1]))))
        sig[met]=(err,e3pred,errpk,e1pred)
    for k,lam in enumerate(LAM):
        passed=np.isfinite(pk[:,k])
        valid=np.isfinite(peaks[:,k])&np.isfinite(peaks[:,1])
        shift=peaks[valid,k]-peaks[valid,1]
        err=errors(obs,pk[:,k])
        sr=dict(**common,ridge=lam,n_native=len(units),passed=int(np.isfinite(peaks[:,k]).sum()),n_draws=len(obs),
                median_peak=quant(peaks[:,k],.5),peak_p25=quant(peaks[:,k],.25),peak_p75=quant(peaks[:,k],.75),
                e2=med(err),e2_given_peak=med(err[passed]) if passed.any() else np.nan,
                e2_aggregated=med(errors(tunit,peaks[:,k])),median_t_minus_peak=quant(obs-pk[:,k],.5),
                paired_n=len(shift),median_peak_shift=quant(shift,.5),left=int(sum(shift<0)),same=int(sum(shift==0)),right=int(sum(shift>0)),
                seed_pass=np.nan,seed_e2=np.nan,seed_e2_given_peak=np.nan)
        if ds=="prism":
            sp=np.array([r["seedpeaks"][k] for r in rows],float)
            passed_s=np.isfinite(sp)
            sr.update(seed_pass=sum(passed_s),seed_e2=med(errors(obs,sp)),seed_e2_given_peak=med(errors(obs,sp)[passed_s]) if passed_s.any() else np.nan)
        sens.append(sr)
    # Paired percentile intervals for differences of medians. Recompute the
    # design forecast from resampled block x seed predictions for each draw.
    rng=np.random.default_rng(50051)
    ncluster=len(units) if ds=="prism" else 12
    boot=rng.integers(0,ncluster,size=(5000,ncluster))
    for contrast in ("sigma","conditional","oracle"):
        width_est=[]
        peak_est=[]
        for meth in ("iso",contrast):
            err,pred,errpk,_=sig[meth]
            if ds=="prism":
                width_est.append(np.median(cube(err)[boot],axis=(1,2)))
                peak_est.append(np.median(errpk[boot],axis=1))
            else:
                v=np.transpose(cube(err)[:,boot,:],(1,0,2,3))
                width_est.append(np.median(v.reshape(len(boot),-1),axis=1))
                fore=np.median(cube(pred)[:,boot,:],axis=(2,3)).T
                peak_est.append(np.median(errors(fore,peaks[:,1]),axis=1))
        for target,arr,ind in [("E1",width_est,0),("E3",peak_est,2)]:
            lo,hi=np.percentile(arr[1]-arr[0],[2.5,97.5])
            diff.append(dict(**common,contrast=contrast+"-iso",target=target,
                             delta=med(sig[contrast][ind])-med(sig["iso"][ind]),lo=lo,hi=hi,clusters=ncluster))
    if subset=="original": return
    for j,r in enumerate(rows):
        record=dict(dataset=ds,tag=tag,unit=r["unit"],block=r["block"],seed=r["seed"],q=r["q"],rank_BF=r["rank"],
                    pairs=r["m"],nodes=r["n"],active=r["active"],t_obs=obs[j],p_lo=pk[j,0],p_main=pk[j,1],p_hi=pk[j,2],
                    seed_peak_lo=r.get("seedpeaks",[None]*3)[0],seed_peak_main=r.get("seedpeaks",[None]*3)[1],seed_peak_hi=r.get("seedpeaks",[None]*3)[2])
        for met in METHOD+BASE+["active","fixed12"]:
            record[met+"_t"]=sig[met][3][j] if met in sig else None
            record[met+"_peak"]=sig[met][1][j] if met in sig else None
        for condition,h in zip(METHOD[1:],r["hist"]):
            # Distribution-free ~95% binomial order-statistic CI at n=127.
            record[condition+"_mc_low"]=hist_quant(h,53)
            record[condition+"_mc_high"]=hist_quant(h,75)
        wide.append(record)
    for i,u in enumerate(units):
        ix=ids==i
        dsum.append(dict(dataset=ds,tag=tag,unit=u,n_draws=int(ix.sum()),t_med=tunit[i],
                         t_lo=quant(obs[ix],.25),t_hi=quant(obs[ix],.75),p_low=peaks[i,0],p_main=peaks[i,1],p_high=peaks[i,2],
                         iso_t=med(sig["iso"][3][ix]),sigma_t=med(sig["sigma"][3][ix]),conditional_t=med(sig["conditional"][3][ix]),
                         oracle_t=med(sig["oracle"][3][ix]),iso_peak=med(sig["iso"][1][ix]),t_minus_peak=tunit[i]-peaks[i,1],
                         e2=med(errors(obs[ix],pk[ix,1]))))
def main():
    outputs=[[] for _ in range(6)]
    rules=get("calibration.json")
    for ds in ("prism","multi"):
        for tag in ("05","15"):
            f=get(f"heldout_{ds}_{tag}.json")
            rows=list(entries(ds,f))
            if ds=="multi":
                panel(ds,tag,"original",f,[r for r in rows if r["q"] in (20,24)],rules[f"{ds}_{tag}"],outputs)
            panel(ds,tag,"full",f,rows,rules[f"{ds}_{tag}"],outputs)
    for name,data in zip(("metrics","sensitivity","paired","measurements","unit_summary","check"),outputs):
        compare_frame(R/(name+".csv"),data)

if __name__=="__main__":
    main()
