"""Summarize both locked part and re-select soft peaks in paired cluster draws."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from study import DATA, R, GRID, MODELS, PROTOCOLS, PLANS, csvout, read, put, utc

RANKS=np.array(list(PLANS))
METHODS=("rank","pairs","nodes","connectivity_regression","fisher","separation","connectivity_multipref","active_nodes")

def estimates(rows):
    groups={}
    for part in ("original","extension"):
        with (R/f"predictions_{part}.csv").open() as f:
            for r in csv.DictReader(f):
                groups.setdefault((r["model"],int(r["q"]),r["protocol"]),[]).append(r)
    peaks=[]
    errs=[]
    for r in rows:
        key=(r["model"],r["q"],r["protocol"])
        base=dict(zip(("model","q","protocol"),key))
        shoulder={f"{side}_{stat}":v for side in ("left","right") for stat,v in zip(("delta","lo","hi"),r[side])}
        obs=r["peak"]
        peaks.append(dict(**base,candidate=r["candidate"],peak=obs,**shoulder))
        fits=groups[key]
        assert len(fits)==36
        for method in METHODS:
            vals=[float(x[method]) for x in fits if x[method]!=""]
            forecast=float(np.median(vals)) if len(vals)>18 else None
            error=float((forecast is None)!=(obs is None)) if forecast is None or obs is None else abs(forecast-obs)/obs
            errs.append(dict(**base,method=method,observed=obs,predicted=forecast,present=len(vals),relative_error=error))
    csvout("peaks.csv",peaks)
    csvout("errors.csv",errs)
    return peaks,errs

def bootstrap_draws():
    rng=np.random.default_rng(42051)
    blocks=[]
    weights=[]
    for _ in range(2000):
        blocks.append(rng.integers(12,size=12))
        weights.append(np.bincount(rng.integers(96,size=96),minlength=96))
    return np.array(blocks),np.array(weights)/96

def positions(model,draws,weights):
    result=[]
    for q in RANKS:
        risks=np.load(DATA/f"risk_{model}_{q}.npy")[0]
        pooled=(weights @ risks.reshape(-1,96).T).reshape(len(weights),12,3,len(GRID))
        sampled=pooled[np.arange(len(weights))[:,None],draws]
        curve=np.median(sampled,axis=(1,2))
        candidate=GRID[curve.argmax(axis=1)]
        for i in [0,1999]:
            ip=np.repeat(np.arange(96),np.rint(96*weights[i]).astype(int))
            direct=np.median(risks[draws[i]][:,:,:,ip].mean(-1),axis=(0,1))
            assert np.allclose(curve[i],direct,rtol=0,atol=1e-12)
        result.append(candidate)
    return np.stack(result,axis=1)

def ols(q,peaks):
    centered=q-q.mean()
    slope=peaks@centered/(centered@centered)
    return slope,peaks.mean(axis=-1)-slope*q.mean()

def slope_summary(peaks):
    draws,weights=bootstrap_draws()
    result=[]
    bootrows=[]
    for model in MODELS:
        boot=positions(model,draws,weights)
        actual={r["q"]:r["peak"] for r in peaks if r["model"]==model and r["protocol"]=="soft"}
        for subset,sl in [("full",slice(None)),("active32",slice(1,None))]:
            q=RANKS[sl]
            y=[actual[i] for i in q]
            valid=all(v is not None for v in y)
            beta,intercept=ols(q,np.array(y)) if valid else (None,None)
            bb,aa=ols(q,boot[:,sl])
            ci=np.percentile(bb,[2.5,97.5])
            decision="mixed"
            if valid and ci[0]>0 and ci[0]<=1<=ci[1]:
                decision="supported"
            elif valid and ci[1]<=0:
                decision="unsupported"
            result.append(dict(model=model,subset=subset,ranks=q,slope=beta,intercept=intercept,
                          slope_ci95=ci if valid else None,intercept_ci95=np.percentile(aa,[2.5,97.5]) if valid else None,
                          p_positive=float((bb>0).mean()) if valid else None,decision=decision))
            for i in range(len(bb)):
                bootrows.append(dict(model=model,subset=subset,rep=i,slope=bb[i],intercept=aa[i],
                                     **{f"argmax_q{v}":int(z) for v,z in zip(RANKS,boot[i])}))
    csvout("bootstrap.csv",bootrows)
    return result

def figure(peaks,errs,slopes,output=None):
    plt.rcParams.update({"font.size":8,"legend.fontsize":7.5,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
    fig,axes=plt.subplots(1,2,figsize=(6.75,3.0),sharex=True,sharey=True)
    for ax,p in zip(axes,PROTOCOLS):
        ax.plot([16,24],[16,24],ls=":",color="#626873",lw=1.4,label="Identity (d = q)")
        if p=="hard":
            y=[next(r["predicted"] for r in errs if r["protocol"]==p and r["q"]==q and r["method"]=="separation") for q in RANKS]
            ax.plot(RANKS,y,ls="--",lw=1.8,color="#784c88",label="BT separation forecast")
        for model,color,marker,size,label in [("05","#005a78","o",6,"0.5B observed"),("15","#c14d27","x",4.5,"1.5B observed")]:
            y=[next(r["peak"] for r in peaks if r["model"]==model and r["protocol"]==p and r["q"]==q) for q in RANKS]
            ax.plot(RANKS,[np.nan if v is None else v for v in y],lw=1.3,color=color,alpha=.65,ls="-" if model=="05" else "--")
            ax.plot(RANKS,y,ls="none",mfc="none",mew=1.3,ms=size,marker=marker,color=color,label=label)
        ax.set(title="Soft targets" if p=="soft" else "Hard targets",xlabel="Comparison-graph rank q",
               xticks=RANKS,xlim=(15.5,24.5))
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
    axes[0].set_ylabel("Peak width d")
    axes[0].set_yticks(np.arange(8,27,2))
    handles,labels=axes[1].get_legend_handles_labels()
    order=[2,3,0,1]
    fig.legend([handles[i] for i in order],[labels[i] for i in order],loc="lower center",ncol=4,frameon=False)
    fig.subplots_adjust(bottom=.27,left=.08,right=.985,top=.91,wspace=.1)
    fig.savefig(output or R/"peak_vs_rank.pdf")
    plt.close(fig)

def main():
    rows=sorted(read(R/"observed_original.json")+read(R/"observed_extension.json"),
                key=lambda r:(r["model"],r["q"],PROTOCOLS.index(r["protocol"])))
    peaks,errs=estimates(rows)
    csvout("curves.csv",[dict(model=r["model"],q=r["q"],protocol=r["protocol"],width=int(d),median_nll=v)
                                   for r in rows for d,v in zip(GRID,r["curve"])])
    slopes=slope_summary(peaks)
    mean_errors=[]
    for model in MODELS:
        for p in PROTOCOLS:
            for m in METHODS:
                values=[r["relative_error"] for r in errs if (r["model"],r["protocol"],r["method"])==(model,p,m)]
                assert len(values)==5
                mean_errors.append(dict(model=model,protocol=p,method=m,mean_relative_error=np.mean(values)))
    figure(peaks,errs,slopes)
    put(R/"summary.json",dict(utc=utc(),models={"05":"Qwen2.5-0.5B-Instruct","15":"Qwen2.5-1.5B-Instruct"},
            blocks=12,projections=3,test_prompts=96,human_votes=752,bootstrap_reps=2000,bootstrap_seed=42051,
            decision=slopes[0]["decision"],slopes=slopes,graphs=read(R/"graphs.json"),
            reproduction=read(R/"reproduction.json"),peaks=peaks,mean_errors=mean_errors,
            hard_forecasts={q:v["grid"] for part in ("original","extension") for q,v in read(R/f"cones_{part}.json")["forecasts"].items()}))

if __name__=="__main__":
    main()
