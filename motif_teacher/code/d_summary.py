"""check all shards, keep raw design widths, and score against the preselected comparators."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/replay"))
from compare_records import compare_frame

def main():
    pieces=sorted((ROOT/'tmp').glob('d_*.csv'))
    keys=['motif','N','k']
    if pieces:
        assert len(pieces)==3600
        cols=keys+['rep','T','cpu_s']
        t=pd.concat([pd.read_csv(p, header=None, names=cols) for p in pieces], ignore_index=True)
        pred=pd.read_csv(R/'d_predictions.csv')
        t=t.merge(pred[keys+['q0']],validate='many_to_one')
        t['infinite']=t['T']>t.N*t.q0
        t.loc[t.infinite,'T']=np.inf
        t=t.sort_values(keys+['rep'])
        t.to_csv(R/'d_designs.csv.gz',index=False)
    else:
        t=pd.read_csv(R/'d_designs.csv.gz')
        pred=pd.read_csv(R/'d_predictions.csv')
    assert len(t)==18000 and not t.duplicated(keys+['rep']).any()
    assert t.groupby(keys).rep.agg(set).map(lambda x:x==set(range(400))).all()
    rank=int(binom.ppf(.025,400,.5))
    obs=t.groupby(keys)['T'].agg(observed='median',lo=lambda v:np.sort(v)[rank-1],hi=lambda v:np.sort(v)[-rank],n='size')
    s=pred.merge(obs.reset_index(),on=keys,validate='one_to_one')
    s['rank']=s.q0*s.N
    for ix,row in s.iterrows():
        other=[.5,2] if row.k in (0,1,4) else [0,1,4]
        s.loc[ix,'constant']=s[(s.motif==row.motif)&(s.N==row.N)&s.k.isin(other)].observed.median()
    for key in ['phase_transition','independent_votes','rank','constant']:
        s['error_'+key]=(s[key]/s.observed-1).abs()
    s=s.merge(pd.read_csv(R/'d_realized_marginal.csv'),on=keys,validate='one_to_one')
    s['error_realized_independent']=(s.realized_independent/s.observed-1).abs()
    s['signed_independent']=s.independent_votes/s.observed-1
    s['ratio']=s.observed/s['rank']
    s['alpha_gap']=(s.ratio-s.alpha).abs()
    scores=s.sort_values(['motif','N','k'])
    groupcols=['error_phase_transition','error_independent_votes','error_constant','error_rank','signed_independent','alpha_gap']
    summary=s[s.k>0].groupby('N')[groupcols].mean().reset_index()
    for name,table in [('d_scores.csv',scores),('d_positive_by_n.csv',summary)]:
        if pieces:
            table.to_csv(R/name,index=False)
        else:
            compare_frame(R/name,table)
    print('validated 18000 designs; finite median cells',np.isfinite(s.observed).sum(),'infinite',t.infinite.sum(),flush=True)
if __name__=='__main__': main()

