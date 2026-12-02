"""Summarize the paired design paths and draw the publication figure."""
import time
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parents[1] / "results"
COLORS = {"LS":"#166581","BT":"#ac4c25"}
mpl.rcParams.update({"font.size":8,"pdf.fonttype":42,"font.family":"DejaVu Sans","axes.spines.top":False,
                     "axes.spines.right":False,"axes.labelcolor":"#17282d"})


def main(output=None):
    cpu = time.process_time()
    fig, axes = plt.subplots(2,2,figsize=(6.75,4.4),sharex=True,layout="constrained")
    rows, slopes = [], []
    for col,q in enumerate((24,96)):
        df = pd.read_csv(OUT/f"designs_q{q}.csv.gz", dtype={"seed":str})
        assert df.seed.nunique()==2000 and len(df)==40000
        const = np.sqrt(q/2)*np.log(4)/np.sqrt(2*np.pi)
        for row,metric in enumerate(("norm","R0")):
            theory = const if row==0 else const/np.sqrt(np.pi)
            ax = axes[row,col]
            for loss in ("LS","BT"):
                panel = df.set_index(["seed", "lambda"])[f"{loss}_{metric}"].unstack("lambda")
                assert panel.shape==(2000,20) and np.isfinite(panel).all().all()
                x = -np.log(panel.columns.to_numpy())
                values = panel.to_numpy()
                y = values.mean(axis=0)
                se = values.std(axis=0,ddof=1)/np.sqrt(len(values))
                for lam,mu,err in zip(panel.columns,y,se):
                    rows.append(dict(q=q,loss=loss,metric=metric,lam=lam,n=len(values),
                                     mean=mu,se=err,lower95=mu-1.96*err,upper95=mu+1.96*err))
                X = x[:5]-x[:5].mean()
                indiv = values[:,:5]@X/(X@X)
                slope = indiv.mean()
                err = indiv.std(ddof=1)/np.sqrt(len(values))
                lo,hi = slope-1.96*err,slope+1.96*err
                decision = "supported" if 0<lo<=theory<=hi else "mixed" if slope>0 else "unsupported"
                slopes.append(dict(q=q,loss=loss,metric=metric,slope=slope,se=err,lower95=lo,
                                   upper95=hi,theory=theory,ratio=slope/theory,decision=decision))
                color = COLORS[loss]
                ax.fill_between(x,y-1.96*se,y+1.96*se,color=color,alpha=.13,linewidth=0)
                ax.plot(x,y,"o-",markersize=2.4,lw=1.3,color=color)
                ax.plot(x[:5],theory*X+y[:5].mean(),"--",color="#282828",lw=1.3)
            ax.grid(axis="y",alpha=.19)
            ax.set_ylim(bottom=0)
            if row==0:
                ax.set_title(f"q = d = {q}",loc="left",fontweight="bold")
            if col==0:
                ax.set_ylabel("Mean head norm" if row==0 else "Mean null risk (nats/pair)")
            if row==1:
                ax.set_xlabel(r"$\log(1/\lambda)$")
    fig.legend(handles=[Line2D([],[],color=COLORS["LS"],label="Least squares"),
                        Line2D([],[],color=COLORS["BT"],label="Logistic BT"),
                        Line2D([],[],color="#282828",ls="--",label="Theoretical slope, anchored per curve")],
               loc="outside lower center",ncol=3,frameon=False)
    if output is not None:
        fig.savefig(output)
        plt.close(fig)
        return
    fig.savefig(OUT/"ridge_scaling.pdf")
    fig.savefig(OUT/"ridge_scaling.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/"curves.csv",index=False)
    pd.DataFrame(slopes).to_csv(OUT/"slopes.csv",index=False)
    (OUT/"analysis.json").write_text(json.dumps({"slopes":slopes,"cpu_seconds":time.process_time()-cpu},indent=2))

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    main(parser.parse_args().output)

