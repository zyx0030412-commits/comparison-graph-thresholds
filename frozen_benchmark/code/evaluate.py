"""Analyze saved predictions using paired training-block / test-prompt resampling."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import warnings
import numpy as np
from design import GRID,FAMILIES,PROTOCOLS,RIDGES,VIEWS,SPLITS,blocks

G=np.array(GRID)
D1,D2=[GRID.index(d) for d in [224,240]]
B=2000


def write_csv(name,rows):
    if not rows:
        return
    with Path("results",name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def samples(n,external):
    rng=np.random.default_rng(224240)
    blocks_draw=rng.integers(8,size=(B,8))
    prompt_draw=rng.integers(n,size=(B,1 if external else 8,n))
    return blocks_draw,np.broadcast_to(prompt_draw,(B,8,n))


def intervals(risks,ext,peak,left,right):
    # b,s,d,p. Compute paired prompt differences before taking the replication median.
    pairs=[(D2,D1)]+([(peak,left),(peak,right)] if peak is not None else [])
    block,pi=samples(risks.shape[-1],ext)
    out=[]
    for a,b in pairs:
        delta=risks[:,:,a,:]-risks[:,:,b,:]
        if not np.isfinite(delta).all():
            out.append([None,None,None])
            continue
        point=float(np.median(delta.mean(-1)))
        vals=[]
        for j in range(0,B,100):
            ids=block[j:j+100]
            ps=pi[j:j+100]
            batch=delta[ids[:,:,None,None],np.arange(3)[None,None,:,None],ps[:,:,None,:]]
            vals.extend(np.median(batch.mean(-1),axis=(1,2)))
        out.append([point,*np.quantile(vals,[.025,.975]).tolist()])
    return out


def candidates(curve,q):
    l,r=[int(np.argmin(abs(G-v*q))) for v in (.7,1.4)]
    inside=np.asarray(curve[l+1:r])
    if len(inside)==0 or not np.isfinite(curve[l:r+1]).all():
        return l,r,None
    peak=l+1+int(np.argmax(inside))
    return l,r,peak


def classify(risks,q,external=False):
    curve=np.median(risks.mean(-1),axis=(0,1))
    l,r,j=candidates(curve,q)
    ints=intervals(risks,external,j,l,r)
    known=j is not None
    promoted=known and all(s[0] is not None and s[0]>=.02 and s[1]>0 for s in ints[1:])
    return dict(known=known,peak=int(G[j]) if promoted else None,shoulders=[int(G[l]),int(G[r])],
                candidate=int(G[j]) if known else None,delta=ints[0],prominences=ints[1:])


def replicate_peak(risk,q):
    curve=risk.mean(-1)
    l,r,j=candidates(curve,q)
    if j is None:
        return False,None
    rng=np.random.default_rng(224240)
    indices=rng.integers(risk.shape[-1],size=(B,risk.shape[-1]))
    for side in (l,r):
        diff=risk[j]-risk[side]
        if diff.mean()<.02 or np.quantile(diff[indices].mean(-1),.025)<=0:
            return True,None
    return True,int(G[j])


def main():
    forecast_record=json.loads(Path("results/predictions.json").read_bytes())
    forecasts=defaultdict(list)
    for rec in forecast_record["records"]:
        forecasts[rec["family"],rec["protocol"],rec["ridge"],rec["block"],rec["seed"]].append(rec)
    groups=[]
    curves=[]
    errors=[]
    diagnostics=[]
    ledger=[]
    lp_diag=[]
    for view in VIEWS:
        for family,sizes in FAMILIES.items():
            q=24*(12-len(sizes))
            store=defaultdict(list)
            for name,idx in blocks("heldout"):
                blockdata=defaultdict(list)
                for seed in range(3):
                    with np.load(f"data/heldout_fits/{name}_{seed}_{family}_{view}.npz") as file:
                        for key in (*SPLITS,"diagnostics","extra","separation","design_max_row_norm"):
                            blockdata[key].append(file[key])
                        if view=="raw":
                            for p,values in json.loads(str(file["ledger"])).items():
                                ledger.append(dict(block=name,seed=seed,family=family,protocol=p,**values))
                for key,z in blockdata.items():
                    store[key].append(z)
            store={key:np.array(v) for key,v in store.items()}
            for i,p in enumerate(PROTOCOLS):
                for k,lam in enumerate(RIDGES):
                    for j,d in enumerate(G):
                        diag=store["diagnostics"][:,:,i,k,j].reshape(-1,9)
                        valid=np.isfinite(diag[:,0])
                        sep=store["separation"][:,:,i,j]
                        extra=store["extra"][:,:,i,k,j].reshape(-1,4)
                        meds=np.nanmedian(diag,axis=0)
                        diagnostics.append(dict(view=view,family=family,protocol=p,ridge=lam,d=int(d),finite_fits=int(valid.sum()),
                             full=int((sep==2).sum()),quasi=int((sep==1).sum()),finite_mle=int((sep==0).sum()),
                             obj=meds[0],ce=meds[1],max_gradient=np.nanmax(diag[:,2]),median_norm=meds[3],
                             smin=meds[4],smax=meds[5],rank=meds[6],effective_df=meds[7],min_signed_margin=meds[8],
                             identifiable_condition=np.nanmedian(diag[:,5]/diag[:,4]),
                             design_radius=np.median(store["design_max_row_norm"][:,:,int(p=="raw8_budget"),j]),
                             same_win=np.nanmedian(extra[:,0]),same_KL=np.nanmedian(extra[:,1]),
                             new_win=np.nanmedian(extra[:,2]),new_KL=np.nanmedian(extra[:,3])))
                    for split in SPLITS:
                        risks=store[split][:,:,i,k]
                        v=risks.mean(-1).reshape(24,len(G))
                        for j,d in enumerate(G):
                            finite=v[:,j][np.isfinite(v[:,j])]
                            if len(finite):
                                lo,med,hi=np.quantile(finite,[.1,.5,.9])
                                curves.append(dict(view=view,graph=family,protocol=p,ridge=lam,split=split,d=int(d),
                                         n=len(finite),mean=finite.mean(),median=med,p10=lo,p90=hi))
                        if view!="raw" or split not in SPLITS[:2]:
                            continue
                        actual_q=store["diagnostics"][:,:,i,1,-1,6] if p=="raw8_budget" else np.full((8,3),q)
                        res=classify(risks,float(np.median(actual_q)),split=="new_prompt")
                        groups.append(dict(view=view,family=family,protocol=p,ridge=lam,split=split,**res))
                        if split=="new_prompt":
                            continue
                        for b in range(8):
                            for s in range(3):
                                known,obs=replicate_peak(risks[b,s],actual_q[b,s])
                                delta=(risks[b,s,D2]-risks[b,s,D1]).mean()
                                for pred in forecasts[family,p,lam,f"b24_{b}",s]:
                                    peak=pred["peak"]
                                    # Missing a measured peak is a 100% error, false positives reported separately.
                                    err=None if not known or obs is None else abs(peak-obs)/obs if peak else 1.
                                    errors.append(dict(block=b,seed=s,family=family,protocol=p,ridge=lam,rule=pred["rule"],
                                      known=known,obs=obs,pred=peak,available=pred["available"],rel_error=err,
                                      correct_presence=known and pred["available"] and ((peak is None)==(obs is None)),
                                      observed_delta=delta,pred_delta=pred["predicted_delta"],
                                      correct_sign=bool(np.isfinite(delta) and pred["sign"]==np.sign(delta))))
                                if p in ["raw8","hard"] and lam==.0001:
                                    transitions=store["separation"][b,s,i]
                                    partial=np.flatnonzero(transitions!=0)
                                    full=np.flatnonzero(transitions==2)
                                    post_preds={}
                                    for kind,ix in (("recession",partial),("full",full)):
                                        rule=forecast_record["post_label_calibration"].get(f"{p}_{kind}_{'present' if len(ix) else 'absent'}")
                                        pred=None
                                        if rule and rule["peak_rate"]>.5:
                                            x=G[ix[0]]*rule["scale"] if len(ix) and rule["scale"] is not None else rule["median_peak"]
                                            if x is not None:
                                                pred=int(G[np.argmin(abs(G-x))])
                                        post_preds[kind+"_supported"]=bool(rule)
                                        post_preds[kind+"_pred"]=pred
                                    lp_diag.append(dict(block=b,seed=s,family=family,protocol=p,
                                      empirical_peak=obs,known=known,q=q,first_recession=int(G[partial[0]]) if len(partial) else None,
                                      first_full=int(G[full[0]]) if len(full) else None,**post_preds))
    write_csv("loss_curves.csv", [r for r in curves if r["protocol"] in ("oracle","smooth","raw8","hard")])
    write_csv("text_diagnostics.csv",diagnostics)
    write_csv("predictor_errors.csv",errors)
    write_csv("observed_separation.csv",lp_diag)
    write_csv("label_ledger.csv",ledger)
    Path("results/text_criteria.json").write_text(json.dumps(groups,indent=2,allow_nan=False))
if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        main()

