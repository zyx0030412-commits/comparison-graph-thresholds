"""Aggregate locked predictions. Bootstrap indices address users in sorted ID order."""
import sys
import pandas as pd
from shared import *
from heads import peak, edges
from common import key

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/replay"))
from compare_records import compare_frame

def publish(name,records):
    compare_frame(OUT/name,records)

def geom_tables():
    overview=[]; seeds=[]; sens=[]
    for tag in ("05","15"):
        g=pd.read_csv(OUT/f"geometry_{tag}.csv.gz")
        f=pd.read_csv(OUT/f"forecast_{tag}.csv.gz")
        for (group,condition),gg in g.groupby(["group","condition"]):
            ff=f[(f.group==group)&(f.condition==condition)]
            per=gg.groupby("u")
            late=ff.argmax>ff.q
            overview.append(dict(tag=tag,group=group,condition=condition,n=len(ff),q_min=ff.q.min(),q_med=ff.q.median(),q_max=ff.q.max(),
                fullrank=int((per.rank_BF.first()==per.q.first()).sum()),sat=int(per.apply(lambda t: (t.saturation==t.q).all()).sum()),
                rank_nested=int(per.rank_nested.all().sum()),monotone=int(per.monotone_tol.all().sum()),
                pass_old=int(per.spread_old.apply(lambda t: (t<1e-8).all()).sum()),
                spread_med=per.spread_old.max().median(),spread_max=gg.spread_old.max(),
                pass_proj=int(per.spread_projector.apply(lambda t:(t<1e-8).all()).sum()),
                proj_max=gg.spread_projector.max(),C_rel=gg.C_rel.max(),rel_diff=gg.rel_diff.max(),
                argmax_late=int(late.sum()),old_late=int((ff.old>ff.q).sum()),old_missing=int(ff.old.isna().sum()),
                stable_eq_q=int((ff.stable==ff.q).sum())))
            for s,sg in gg.groupby("seed"):
                seeds.append(dict(tag=tag,group=group,condition=condition,seed=s,n=len(sg),old_argmax_late=(sg.old_argmax>sg.q).sum(),
                                  late_interior=((sg.old_argmax>sg.q)&(sg.old_argmax<max(GRID))).sum(),
                                  missing=sg.old_argmax.isin([min(GRID),max(GRID)]).sum(),max_spread=sg.spread_old.max(),
                                  median_spread=sg.spread_old.median(),projector_max_spread=sg.spread_projector.max()))
            for eps,col in [(1e-6,"eps6"),(1e-8,"stable"),(1e-10,"eps10")]:
                sens.append(dict(tag=tag,group=group,condition=condition,eps=eps,n=len(ff),eq_q=(ff[col]==ff.q).sum(),
                                 different=(ff[col].fillna(-1)!=ff.stable.fillna(-1)).sum(),missing=ff[col].isna().sum()))
    publish("geometry_summary.csv",overview);publish("geometry_seeds.csv",seeds);publish("epsilon.csv",sens)

def peak_tables():
    scored=[]; scales=[]
    for tag in ("05","15"):
        ff=pd.read_csv(OUT/f"forecast_{tag}.csv.gz").sort_values("u")
        curves=pd.read_csv(ARCH/f"curves_{tag}.csv.gz")
        observed={(r["u"],r["protocol"],r["mode"]):r["peak"] for r in obj(ARCH/f"outcomes_{tag}.json")}
        for idx,g in curves.groupby(["u","protocol","mode"]):
            assert peak(g.sort_values("d").nll.values)==observed[idx]
        dd={(r["u"],r["protocol"]):r["obs"] for r in obj(ARCH/f"calibration_{tag}.json")["development"]}
        for condition in CONDITIONS:
            dev=ff[(ff.condition==condition)&(ff.group=="dev")]
            heldout=ff[(ff.condition==condition)&(ff.group=="heldout")]
            def safe(x):return int(x) if pd.notna(x) else None
            for i,mode in enumerate(MODES):
                dp=[dd[u,condition][i] for u in dev.u]
                for meth in METHODS:
                    if meth=="sep" and condition!="H":continue
                    c=scale([safe(x) for x in dev[meth]],dp)
                    scales.append(dict(tag=tag,condition=condition,mode=mode,method=meth,c=c))
                    for u,x in zip(heldout.u,heldout[meth]):
                        obs=observed[u,condition,mode]
                        for cal,v in [("raw",1.),("cal",c)]:
                            pred=scaled(safe(x),v)
                            scored.append(dict(tag=tag,u=u,condition=condition,mode=mode,method=meth,setting=cal,forecast=pred,
                                               peak=obs,error=error(pred,obs),hit=obs is not None and obs==pred))
    publish("scales.csv",scales);publish("peak_errors.csv.gz",scored)
    df=pd.DataFrame(scored)
    groups=["tag","condition","mode","setting"]
    stats=df.groupby(groups+["method"],as_index=False).agg(n=("u","size"),peaks=("peak","count"),
        median=("error","median"),mean=("error","mean"),hit=("hit","mean"))
    publish("peak_summary.csv", stats)
    paired=[]; users=[]
    for keys,g in df.groupby(groups):
        delta=g.set_index(["u", "method"])["error"].unstack("method").sort_index()
        v=delta.stable-delta["rank"]
        mean,lo,hi=interval(v);med,ml,mh=interval(v,np.median)
        paired.append(dict(zip(groups,keys),mean=mean,lo=lo,hi=hi,median=med,med_lo=ml,med_hi=mh,
                           equal=(v==0).sum(),n=len(v)))
        for u,diff in v.items():
            users.append(dict(zip(groups,keys),u=u,diff=diff))
    publish("peak_paired.csv",paired);publish("peak_paired_users.csv.gz",users)


def learning_tables():
    raw=pd.read_csv(OUT/"learning_users.csv.gz")
    f=pd.read_csv(OUT/"forecast_05.csv.gz")
    q=f[f.group=="heldout"].set_index(["u","condition"]).q.to_dict()
    archive=pd.read_csv(ARCH/"curves_05.csv.gz").rename(columns={"protocol":"condition","accuracy":"acc"})
    weak=raw[((raw.condition=="S")&(raw.method=="zero"))|((raw.condition=="H")&(raw.method=="weak"))]
    eq=archive.merge(weak,on=["u","condition","mode","d"],validate="one_to_one")
    assert len(eq)==len(weak)==128*2*2*len(GRID)
    max_nll=float(np.max(abs(eq.nll_x-eq.nll_y)));max_acc=float(np.max(abs(eq.acc_x-eq.acc_y)))
    assert max_nll<1e-7 and max_acc<1e-12,(max_nll,max_acc)
    atq=raw[raw.d==np.array([near(q[u,a]) for u,a in zip(raw.u,raw.condition)])].copy()
    atq["d"]=0
    raw=pd.concat([raw,atq])
    keys=["condition","mode","d","method"]
    table=raw.groupby(keys,as_index=False).agg(n=("nll","count"),nll_med=("nll","median"),nll_mean=("nll","mean"),
        acc_med=("acc","median"),acc_mean=("acc","mean"))
    publish("learning_summary.csv", table)
    paired=[]
    for (condition,mode,d),g in raw.groupby(["condition","mode","d"]):
        for metric in ["nll","acc"]:
            wide=g.set_index(["u", "method"])[metric].unstack("method").sort_index()
            for tuned in ["global","cv"]:
                for ref in ["constant","population","zero"]+(["weak"] if condition=="H" else []):
                    vals=(wide[ref]-wide[tuned]).dropna()*(1 if metric=="nll" else -1)
                    point,lo,hi=interval(vals) if len(vals) else [np.nan]*3
                    paired.append(dict(condition=condition,mode=mode,d=d,method=tuned,ref=ref,metric=metric,n=len(vals),
                                       mean=point,lo=lo,hi=hi))
    publish("learning_paired.csv",paired)

if __name__=="__main__":
    geom_tables();peak_tables();learning_tables()

