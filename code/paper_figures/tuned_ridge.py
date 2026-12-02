"""Reproduce the tuned_ridge two-panel ridge comparison from the released summary CSV."""
from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "tuned_ridge" / "results"
parser=argparse.ArgumentParser()
parser.add_argument("--data",type=Path,default=RESULTS/"e1_curves.csv")
parser.add_argument("--output",type=Path,default=Path.cwd()/"tuned_ridge.pdf")
args=parser.parse_args()
with args.data.open() as f:
    rows=[r for r in csv.DictReader(f) if r["split"]=="new_prompt" and r["protocol"]=="smooth"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,
                     "axes.spines.right":False,"axes.spines.top":False})
fig,axes=plt.subplots(2,2,figsize=(6.75,4.0),sharex=True,sharey="row",
                     gridspec_kw={"height_ratios":[1.45,1]})
styles=[("zero","Ridgeless","#333333","-","o"),("global","Global ridge","#167594","-","s"),
        ("width","Per-width ridge","#bc581b","--",None)]
for i,(family,q,title) in enumerate([("4C3",192,r"$4C_3$"),("C12",264,r"$C_{12}$")]):
    for row,ax in enumerate(axes[:,i]):
        ax.axvline(q,color=".65",lw=.8,ls=":",zorder=0)
        for condition,label,col,ls,marker in styles[row:]:
            curve=[r for r in rows if r["condition"]==condition and r["family"]==family]
            assert len(curve)==20
            ax.plot([int(r["d"]) for r in curve],[float(r["median"]) for r in curve],
                    color=col,lw=1.5,ls=ls,marker=marker,ms=2.6,label=label)
        ax.set_xlim(-8,541)
        ax.grid(axis="y",color=".89",lw=.6)
        ax.set_axisbelow(True)
    axes[0,i].set_yscale("log")
    axes[0,i].set_ylim(.58,42)
    axes[0,i].yaxis.set_major_locator(FixedLocator([.7,1,3,10,30]))
    axes[0,i].yaxis.set_major_formatter(FormatStrFormatter("%g"))
    axes[0,i].yaxis.set_minor_formatter(NullFormatter())
    axes[0,i].set_title(f"{title}   ·   $q={q}$",fontsize=10)
    axes[1,i].set_ylim(.679,.695)
    axes[1,i].set_yticks([.680,.686,.692])
    axes[1,i].set_xticks([1,128,256,384,528])
    axes[1,i].set_xlabel("Head width  $d$")
axes[0,0].set_ylabel("Held-out NLL\n(nats/pair, log scale)")
axes[1,0].set_ylabel("Tuned NLL\n(nats/pair)")
fig.subplots_adjust(left=.138,right=.981,top=.90,bottom=.222,wspace=.12,hspace=.19)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,
           bbox_to_anchor=(.55,.014))
fig.savefig(args.output)
