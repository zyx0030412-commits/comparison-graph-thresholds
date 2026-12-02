"""Plot deterministic PCA prefixes at zero ridge on independent test prompts."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "coordinate_prefixes" / "results"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=RESULTS)
    parser.add_argument("--output",type=Path,default=Path.cwd()/"pca_prefix.pdf")
    args=parser.parse_args()
    with (args.results/"curves.csv").open(newline="") as f:
        rows=[r for r in csv.DictReader(f) if r["condition"]=="PCA" and r["protocol"]=="smooth" and r["method"]=="Zero"]
    plt.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.linewidth":.65})
    fig,axs=plt.subplots(2,2,figsize=(7.1,4.35),sharex=True,sharey=True,layout="constrained")
    for ax,(family,q,title) in zip(axs.flat,[("4C3",192,r"$4C_3$"),("C12",264,r"$C_{12}$"),
                                ("2C6",240,r"$2C_6$"),("C3C9",240,r"$C_3+C_9$")]):
        ax.axvline(q,ls=(0,(3,3)),lw=.85,color=".5")
        for k,color,marker,line in [(16,"#216382","o","-"),(64,"#ad4d28","s","--")]:
            v=sorted((int(r["d"]),float(r["median"])) for r in rows if int(r["k"])==k and r["family"]==family)
            x,y=np.array(v).T
            ax.plot(x,y,lw=1.25,color=color,marker=marker,ms=2.1,ls=line,label=rf"$d_\star$ = {k}",alpha=.94)
        ax.set_title(f"{title}    q = {q}",fontsize=10,loc="left")
        ax.set(yscale="log",xlim=(-2,535),xticks=[0,128,256,384,512])
        ax.grid(axis="y",color=".90",lw=.7)
        ax.set_axisbelow(True)
    axs[0,0].legend(frameon=False,ncols=2,loc="upper right",fontsize=8,columnspacing=.8,handlelength=1.45)
    ymin,ymax=axs[0,0].get_ylim()
    ticks=[v for v in [.5,1,2,5,10,20,50,100,200,500,1000] if ymin<v<ymax]
    axs[0,0].yaxis.set_major_locator(FixedLocator(ticks))
    axs[0,0].yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    axs[0,0].yaxis.set_minor_formatter(NullFormatter())
    fig.supxlabel("PCA prefix width d",fontsize=9)
    fig.supylabel("Clean NLL (nats/pair, log scale)",fontsize=9)
    fig.savefig(args.output)
    plt.close(fig)
if __name__=="__main__": main()
