"""Make the three-panel appendix figure from the exported rows and summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import argparse
R = Path(__file__).resolve().parents[1]/"results"
parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, default=R/"mechanism.pdf")
args = parser.parse_args()
COLORS = {"4C3":"#00758a", "C12":"#b4512c","C3C9":"#67588d"}
FAMILIES = list(COLORS)
DISPLAY = {"4C3": r"$4C_3$", "C12": r"$C_{12}$", "C3C9": r"$C_3+C_9$"}
plt.rcParams.update({"font.size":8,"axes.titlesize":8.5,"axes.labelsize":8,
                     "xtick.labelsize":7.5,"ytick.labelsize":7.5,
                     "legend.fontsize":7.5,"pdf.fonttype":42,"axes.spines.top":False,
                     "axes.spines.right":False,"font.family":"DejaVu Sans"})
fig, axs = plt.subplots(1,3,figsize=(6.75,2.25),layout="constrained")
a,b,c = axs.flat
a.set_title("(a) Peak height",loc="left",weight="bold")
aa = pd.DataFrame(json.loads((R/"A.json").read_text())["groups"])
for f,g in aa.groupby("family",sort=False):
    a.plot(g.median_a,g.median_loss,"o-",ms=3.5,lw=1.2,color=COLORS[f],label=DISPLAY[f])
a.set(xlabel=r"median $\Vert a\Vert$",ylabel=r"median loss at $d=q$",yscale="log")
a.axhline(np.log(2),color="#646464",lw=.8,ls=":")
a.legend(frameon=False,loc="upper left")
a.text(.98,.075,r"$\varphi=1$: loss $\log 2$",transform=a.transAxes,ha="right",fontsize=7)

b.set_title("(b) Teacher in the student",loc="left",weight="bold")
bb = pd.DataFrame(json.loads((R/"B.json").read_text())["groups"])
for i,f in enumerate(FAMILIES):
    for label,dx,style in (("oracle",-.12,"o"),("smooth",.12,"s")):
        row = bb[(bb.family==f)&(bb.label==label)].iloc[0]
        b.scatter(i+dx,row.median_loss,marker=style,color=COLORS[f],s=22,
                  facecolors="white" if label=="oracle" else COLORS[f])
        b.annotate(f"{row.peaks_at_q}/24",(i+dx,row.median_loss),xytext=(0,6),
                   textcoords="offset points",ha="center",fontsize=6.5)
b.set(xticks=range(3),xticklabels=[DISPLAY[f] for f in FAMILIES],ylabel=r"median loss at $d=q$",yscale="log",xlim=(-.48,2.48))
b.set_ylim(.42,bb.median_loss.max()*2)
b.legend(handles=[Line2D([],[],marker=m,mfc=fc,color="#343434",ls="",label=lbl)
                  for m,fc,lbl in [("o","white","Exact probabilities"),("s","#343434","Smoothed votes")]],
         frameon=False,loc="center left",fontsize=7,handletextpad=.2,borderaxespad=.2)

c.set_title("(c) Tail exponent",loc="left",weight="bold")
cc = pd.DataFrame(json.loads((R/"C.json").read_text())["estimates"])
for f,dx in (("4C3",-1),("C12",1)):
    g = cc[(cc.metric=="null_loss")&(cc.k==32)&(cc.family==f)]
    c.errorbar(g.offset+dx,g.alpha,yerr=[g.alpha-g.lo,g.hi-g.alpha],
               color=COLORS[f],marker="o",ls="",capsize=2,ms=3.5,label=DISPLAY[f])
c.axhline(1,color="#646464",lw=.8,ls="--")
c.set(xlabel=r"width offset $d-q$",ylabel="Hill tail exponent",
      yscale="log",xticks=[-16,0,16],xlim=(-23,23))
c.legend(frameon=False,loc="center right")


fig.savefig(args.output,bbox_inches="tight")
plt.close(fig)
