"""Replay Tables 2–7 and 11–13 at the precision printed in the paper."""
import sys
import numpy as np
from records import ROOT, frame, document, print_tables
from human_tables import tables as human_tables

def teacher():
    keys = ["motif","k","N"]
    designs = frame("motif_teacher","d_designs.csv.gz")
    groups = designs.groupby(keys)["T"]
    assert groups.size().eq(400).all() and len(groups)==45
    forecasts = frame("motif_teacher","d_predictions.csv").set_index(keys).sort_index()
    forecasts["observed"] = groups.median()
    forecasts["rank"] = forecasts.q0 * forecasts.index.get_level_values("N")
    for (motif,k,n), row in forecasts.iterrows():
        other = (.5,2) if k in (0,1,4) else (0,1,4)
        forecasts.loc[(motif,k,n),"constant"] = np.median([forecasts.loc[(motif,j,n),"observed"] for j in other])
    methods = ["phase_transition","independent_votes","constant","rank"]
    errors = forecasts[methods].div(forecasts.observed,axis=0).sub(1).abs().mul(100)
    avg = errors[errors.index.get_level_values("k")>0].groupby("N").mean()
    main = [[str(n), *[f"{v:.1f}" for v in row]] for n,row in avg.iterrows()]
    detail = []
    for motif in ("triangle","double_path","cycle4"):
        for k in (0,.5,1,2,4):
            g = forecasts.loc[(motif,k),:].sort_index()
            e = errors.loc[(motif,k),:].sort_index()
            detail.append([motif, f"{k:g}",f"{g.alpha.iloc[0]:.3f}", " / ".join(f"{v:g}" for v in g.observed),
                           *[" / ".join(f"{v:.1f}" for v in e[m]) for m in methods]])
    head = ["Theorem 5","Theorem 3","Constant","Rank"]
    return {1:(["Copies"]+head,main),2:(["Motif","Strength","Critical ratio","Median T"]+head,detail)}

def frozen():
    f = frame("benchmark_inference","b_instances.csv")
    rows = []
    for method in ("rank","Fisher","pairs","nodes"):
        g = f[f.method==method]
        assert len(g)==len(g.drop_duplicates(["family","block","seed"]))==72
        err = 100*((g.predicted-g.observed).abs()/g.observed).median()
        rows.append([method,f"{err:g}%" if err==0 else f"{err:.1f}%", f"{g.peak.count()}/72",f"{g.slope_hit.sum()}/72"])
    return ["Location variable","Location error","Peak","Slope"], rows

def prefixes():
    f = frame("coordinate_prefixes","peaks.csv").query("method == 'Zero' and protocol == 'smooth' and at_q == True")
    rows = []
    for fam in ("4C3","C12","2C6","C3C9"):
        g = f[f.family==fam].set_index(["k","condition"])
        row = [fam,str(g.q.iloc[0])]
        for k in (16,64):
            for basis in ("PCA","Raw","RP-matched"):
                row.append(f"{g.loc[(str(k),basis),'height']:.2f}")
        rows.append(row)
    return ["Design","Rank","PCA 16","Raw 16","RP 16","PCA 64","Raw 64","RP 64"],rows

def ridge():
    f = frame("benchmark_inference","e_instances.csv").query("split == 'new_prompt' and method == 'cal-global'")
    draws = np.random.default_rng(51005).integers(8,size=(2000,8))
    rows = []
    for protocol in ("smooth","hard"):
        for tau in (.02,.05):
            g = f[(f.protocol==protocol)&(f.tau==tau)]
            assert len(g)==72 and (g.selected==1).all()
            delta = g.groupby("block").delta.mean().to_numpy()
            lo,hi = np.quantile(delta[draws].mean(axis=1),[.025,.975])
            rows.append([protocol,f"{tau:.2f}"," / ".join(f"{x:.2f}" for x in (g.bound.min(),g.bound.median(),g.bound.max())),
                         f"{g.loss_bound.mean():.4f}",f"{g.loss_tuned.mean():.4f}",f"{delta.mean():+.4f} [{lo:.4f}, {hi:.4f}]"])
    return ["Targets","Tau","Ridge min / median / max","Bound loss","Tuned loss","Difference [95% interval]"],rows

def triangles():
    sys.path.insert(0,str(ROOT/"vote_distributions/code"))
    from model import CONDITIONS, PROB, forecast
    obs = frame("vote_distributions","heldout.csv")
    risks = frame("vote_distributions","risk_runs.csv")
    calibration = document("vote_distributions","forecast_record.json")
    rows = []
    for condition,p,label in zip(CONDITIONS[3:], PROB[3:], ("0","1/4","3/4")):
        model = forecast(p)
        g = obs[obs.condition==condition]
        assert len(g)==769
        t = int(g["T"].median())
        r = risks[(risks.condition==condition)&(risks.ridge==1e-4)].groupby("d").nll
        assert r.count().eq(96).all()
        rows.append([label,str(model["lower_median"]),str(t),f"{model['weak_peak']} / {r.median().idxmax()}",
                     str(abs(calibration["constant"]-t)),str(abs(calibration["rank"]-t))])
    return ["Cycle probability","Forecast","Observed","Risk peaks","Constant","Rank"],rows

def tables():
    return teacher() | {3:frozen(),4:prefixes(),5:ridge(),6:triangles()} | human_tables()

if __name__ == "__main__":
    print_tables(tables())
