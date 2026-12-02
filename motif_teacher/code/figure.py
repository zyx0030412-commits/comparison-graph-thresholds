"""Standalone plot for the signal-dependent threshold, using the measured medians."""
from pathlib import Path
import os, tempfile
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',tempfile.mkdtemp(prefix='mpl-'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'legend.fontsize':7.5,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
def main(output):
    d=pd.read_csv(ROOT/'results/d_scores.csv')
    fig,axs=plt.subplots(1,3,figsize=(6.75,2.75),sharey=True)
    handles=[]
    for ax,(method,title) in zip(axs,[('triangle','Triangle'),('double_path','Repeated-edge path'),('cycle4','4-cycle')]):
        v=d[d.motif==method]
        s=v[v.N==256].sort_values('k')
        handles=[ax.plot(s.k,s.alpha,'-',color='#162f40',label=r'Phase transition $\alpha_c$')[0],
                 ax.plot(s.k,s.realized_independent/s['rank'],'--',color='#be642c',label='Independent-vote law, N=256')[0]]
        for N,marker,color,dx in [(16,'o','#5d77aa',-.04),(64,'s','#538a74',0.),(256,'D','#202c35',.04)]:
            z=v[v.N==N].sort_values('k')
            y=z.observed/z['rank']
            h=ax.errorbar(z.k+dx,y,yerr=[y-z.lo/z['rank'],z.hi/z['rank']-y],fmt=marker,
                        ms=3.2,mfc='white',color=color,capsize=1.5,lw=.9,label=f'Observed, N={N}')
            handles.append(h)
        ax.set_title(title);ax.set_xlabel('Teacher strength κ');ax.set_xticks([0,1,2,3,4])
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.17)
    axs[0].set_ylabel('Median first width / rank')
    fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,columnspacing=1.2,handlelength=1.8)
    fig.subplots_adjust(bottom=.36,top=.9,left=.085,right=.99,wspace=.12)
    fig.savefig(output,dpi=190,bbox_inches='tight')
if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"results/teacher_signal.pdf")
    main(parser.parse_args().output)

