"""Compute medians, bootstrap intervals and peak locations on Gaussian graph families."""
import csv
import json
import numpy as np
from common import FAMILIES,FRESH,RESULTS,RIDGES,digest,dump,write_csv

def first_median(cdf,grid):
    ok=np.flatnonzero(np.asarray(cdf)>=.5)
    return int(grid[ok[0]]) if len(ok) else None

def main():
    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"code/replay"))
    from compare_records import compare_frame
    archive=Path(__file__).resolve().parents[1]/"results"
    forecasts=json.loads((archive/"predictions.json").read_text())["records"]
    with (archive/"fresh_rows.csv").open() as f:
        rows=list(csv.DictReader(f))
    expected=2*2*48*len(FRESH)*len(RIDGES)
    keys={(r["graph"],r["law"],r["seed"],r["d"],r["ridge"]) for r in rows}
    assert len(keys)==len(rows)==expected
    bootstrap=np.random.default_rng(31519).integers(48,size=(2000,48))
    groups=[]
    curves=[]
    for pred in forecasts:
        name,law=pred["graph"],pred["law"]
        if name not in FAMILIES[:2]:
            continue
        for lam in RIDGES:
            select=[r for r in rows if (r["graph"],r["law"],float(r["ridge"]))==(name,law,lam)]
            select.sort(key=lambda r:(int(r["seed"]),int(r["d"])))
            nll=np.array([float(r["nll"]) for r in select]).reshape(48,-1)
            states=np.array([r["state"] for r in select]).reshape(nll.shape)
            rec=(states!="finite").mean(0)
            full=(states=="full").mean(0)
            med=np.median(nll,axis=0)
            j=1+int(np.argmax(med[1:-1]))
            prom=[]
            for endpoint in [0,-1]:
                diff=nll[:,j]-nll[:,endpoint]
                vals=np.median(diff[bootstrap],axis=1)
                prom.append([np.median(diff),*np.quantile(vals,[.025,.975])])
            peak=int(FRESH[j]) if all(x[0]>=.02 and x[1]>0 for x in prom) else None
            err=None if lam!=1e-4 else (abs(pred["weak_candidate"]-peak)/peak if peak else 1.)
            qerr=None if lam!=1e-4 else (abs(pred["q"]-peak)/peak if peak else 1.)
            lp=first_median(rec,FRESH)
            groups.append(dict(graph=name,law=law,ridge=lam,q=pred["q"],candidate=int(FRESH[j]),
                peak=peak,prominences=prom,pred_lp=pred["grid_median"],obs_lp=lp,
                obs_full_median=first_median(full,FRESH),n_recession=int(rec[-1]*48),n_full=int(full[-1]*48),
                pred_weak=pred["weak_candidate"],rel_error=err,q_rel_error=qerr,
                lp_pass=bool(lp is not None and abs(lp-pred["grid_median"])<=4),
                weak_pass=bool(peak and err<=.15 and err<qerr) if lam==1e-4 else None,
                strong_pass=peak is None if lam==1. else None))
            for k,d in enumerate(FRESH):
                lo,hi=np.quantile(nll[:,k],[.1,.9])
                curves.append(dict(graph=name,law=law,ridge=lam,d=d,nll=med[k],p10=lo,p90=hi,
                    recession=rec[k],full=full[k],forecast=pred["cdf"][k]))
    reference=json.loads((archive/"criteria.json").read_bytes())
    assert len(groups)==len(reference["groups"])
    for observed, saved in zip(groups,reference["groups"]):
        for field, value in observed.items():
            if isinstance(value,(float,list)):
                np.testing.assert_allclose(value,saved[field],rtol=1e-10,atol=1e-12)
            else:
                assert value==saved[field], field
    compare_frame(archive/"fresh_curves.csv",curves)
    print("Checked Gaussian graph scores for all",len(groups),"conditions.")
if __name__=="__main__":
    main()
