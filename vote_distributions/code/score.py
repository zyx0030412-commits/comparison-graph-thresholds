"""Score the saved predictions after opening. Output empirical integer CDF and risk bands."""
import csv
from itertools import combinations
import numpy as np
from common import write_csv
from model import ROOT, OUT, GRID, CONDITIONS, read, digest, create, progress

def rows(name):
    with (OUT/name).open(newline="") as f:
        return list(csv.DictReader(f))

def lower_quantile(cdf, p):
    return next((d for d,v in enumerate(cdf) if v>=p), float("inf"))

def main():
    forecast_record=read(OUT/"forecast_record.json")
    observations=rows("heldout.csv")
    risks=rows("risk_runs.csv")
    assert len(observations)==3*769 and len(risks)==3*96*len(GRID)*2
    conditions, fits, cdfs, peaks, curves=[],[],[],[],[]
    bound=np.sqrt(np.log(2*3/.05)/(2*769))
    for condition_id,condition in enumerate(CONDITIONS[3:],3):
        rec=forecast_record["records"][condition]
        sample=sorted((r for r in observations if r["condition"]==condition),key=lambda r:int(r["rep"]))
        assert [int(r["rep"]) for r in sample]==list(range(769))
        T=np.array([float(r["T"]) for r in sample])
        assert np.all(np.isinf(T)==np.array([int(r["cyclic"])==12 for r in sample]))
        F=np.array(rec["cdf"])
        Fn=np.mean(T[:,None]<=np.arange(len(F)),axis=0)
        true,obs=rec["lower_median"],lower_quantile(Fn,.5)
        ks=max(abs(F-Fn))
        for d,(a,b) in enumerate(zip(F,Fn)):
            cdfs.append(dict(condition=condition,d=d,forecast=a,observed=b))
        conditions.append(dict(condition=condition,median_pred=true,median_obs=obs,ci_low=lower_quantile(Fn,.5-bound),
                    ci_high=lower_quantile(Fn,.5+bound),forecast_err=abs(true-obs),
                    constant_err=abs(forecast_record["constant"]-obs),rank_err=abs(forecast_record["rank"]-obs),
                    pair_err=abs(forecast_record["pair_count"]-obs),KS=ks,infinite_count=int(np.isinf(T).sum()),
                    infinite_prob=rec["infinity"],cdf_pass=bool(ks<=bound)))
        idx=np.random.default_rng([170322,condition_id]).integers(96,size=(2000,96))
        for lam in (1e-4,.01):
            sr=sorted((r for r in risks if r["condition"]==condition and float(r["ridge"])==lam),
                      key=lambda r:(int(r["rep"]),int(r["d"])))
            assert [(int(r["rep"]),int(r["d"])) for r in sr]==[(i,d) for i in range(96) for d in GRID]
            gs=[float(r["grad"]) for r in sr]
            assert max(gs)<1e-7
            A=np.array([float(r["nll"]) for r in sr]).reshape(96,-1)
            assert np.isfinite(A).all()
            med=np.median(A,axis=0)
            boot=np.median(A[idx],axis=1)
            low,high=np.percentile(boot,[2.5,97.5],axis=0)
            peaks_b=np.array(GRID)[np.argmax(boot,axis=1)]
            ci=np.percentile(peaks_b,[2.5,97.5],method="inverted_cdf")
            peak=GRID[int(np.argmax(med))]
            peaks.append(dict(condition=condition,ridge=lam,peak=peak,low=ci[0],high=ci[1],nll=max(med),
                              forecast=rec["weak_peak"] if lam==1e-4 else "",
                              error=abs(peak-rec["weak_peak"]) if lam==1e-4 else "",maxgrad=max(gs)))
            for j,d in enumerate(GRID):
                curves.append(dict(condition=condition,ridge=lam,d=d,median=med[j],lo=low[j],hi=high[j]))
    for a,b in combinations(conditions,2):
        t=a["median_pred"]-b["median_pred"]
        o=a["median_obs"]-b["median_obs"]
        fits.append(dict(pair=a["condition"]+" / "+b["condition"],eligible=t!=0,ordered=t*o>0,
                    both_win=all(r["forecast_err"]<r["constant_err"] for r in [a,b]),
                    **{k:(a[k]+b[k])/2 for k in ["forecast_err","constant_err","rank_err","pair_err"]}))
    for path,table in [("onset_scores.csv",conditions),("pair_scores.csv",fits),("onset_cdf.csv",cdfs),
                       ("peak_scores.csv",peaks),("risk_curves.csv",curves)]:
        write_csv(OUT/path,table)
if __name__=="__main__":
    main()

