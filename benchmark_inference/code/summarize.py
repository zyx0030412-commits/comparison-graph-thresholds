"""Validate local release tables and compile benchmark summaries (single-threaded)."""
from pathlib import Path
import json,os
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
SRC=ROOT.parent
CV=ROOT.parent/'ridge_validation/results'
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/replay"))
from compare_records import compare_frame

def rd(n):return pd.read_csv(R/(n+'.csv'))
def save(t,n):compare_frame(R/(n+'.csv'),t)
def summarize():
    a=rd('a_distributions')
    assert (a.groupby(['family','scope','block','seed'])['count'].sum()==2000).all()
    a['posq']=a.probability*(a.candidate==a.q);a['qualified_q']=a.probability*(a.peak==a.q)
    a['no_peak']=a.probability*(a.peak==0)
    ap=a.groupby(['scope','family','block','seed','q'])[['posq','qualified_q','no_peak']].sum().reset_index()
    save(ap,'a_probabilities')
    g=ap.groupby(['scope','family']).qualified_q
    save(g.agg(['size','min','median','max','mean']).reset_index(),'a_summary')
    b=rd('b_instances')
    save(b.groupby('method').agg(location=('error','median'),peak=('peak','count'),slope=('slope_hit','sum')).reset_index(),'b_forecast_summary')
    c=rd('c_instances')
    orig=pd.read_csv(SRC/'rank_free_peaks/results/peak_instances.csv').query("protocol=='hard'")
    z=c.merge(orig,on=['family','block','seed'],suffixes=('','_orig'),validate='one_to_one')
    assert len(z)==72 and (z.free_peak==(z.status=='peak')).all() and (z.free_candidate==z.candidate).all()
    for method in ('free','original'):c[method+'_exact']=c[method+'_peak']&(c[method+'_candidate']==c.q)
    save(c.groupby('family')[[s+'_'+e for s in ('free','original') for e in ('peak','exact')]].sum().reset_index(),'c_summary')
    e=rd('e_instances')
    assert len(e)==72*2*2*2*5
    ref=pd.read_csv(CV/'selected_lambda.csv.gz')
    z=e.query("method!='cal-global' and split=='new_prompt' and tau==.02").copy()
    z[['rule','mode']]=z.method.str.split('-',expand=True)
    z=z.rename(columns={'q':'d'}).merge(ref,on=['family','block','seed','protocol','mode','rule','d'],validate='one_to_one')
    assert len(z)==72*2*4 and np.array_equal(z.selected,z.lam)
    curves=pd.read_csv(CV/'loss_curves.csv.gz')
    z=e.query("tau==.02 and method!='cal-global'").copy()
    z[['rule','mode']]=z.method.str.split('-',expand=True)
    keys=['split','family','protocol','mode','rule','d']
    z=z.rename(columns={'q':'d'}).groupby(keys).loss_tuned.mean().reset_index().merge(curves,on=keys,validate='one_to_one')
    assert len(z)==3*2*2*4 and np.max(abs(z.loss_tuned-z['mean']))<1e-10
    ids=np.random.default_rng(51005).integers(8,size=(2000,8))
    erows=[]
    for key,group in e.groupby(['protocol','tau','split','method']):
        v=group.groupby('block').delta.mean().values
        lo,hi=np.quantile(v[ids].mean(1),[.025,.975])
        erows.append(dict(zip(['protocol','tau','split','method'],key))|dict(M=group.M.mean(),bound_mean=group.bound.mean(),
                        bound_min=group.bound.min(),bound_median=group.bound.median(),bound_max=group.bound.max(),
                        selected_counts=json.dumps({str(x):int(n) for x,n in group.selected.value_counts().sort_index().items()}),
                        loss_bound=group.loss_bound.mean(),loss_tuned=group.loss_tuned.mean(),delta=v.mean(),lo=lo,hi=hi))
    save(pd.DataFrame(erows),'e_summary')
    f=rd('f_main'); orig=pd.read_csv(SRC/'tuned_ridge/results/e1_curves.csv').query("d==q and condition=='global'")
    keys=['family','split','protocol'];cmp=f.groupby(keys).loss.median().reset_index().merge(orig,on=keys)
    assert len(cmp)==18 and np.max(abs(cmp.loss-cmp['median']))<1e-10
    def gain(t):
        t['constant']=np.log(2);t['gain']=(t.constant-t.loss)/(t.constant-t.entropy)
        return t
    save(gain(f.groupby(['split','protocol','ridge'])[['loss','entropy']].mean().reset_index()),'f_main_summary')
    archive=SRC/'coordinate_prefixes/results'
    deploy=pd.read_csv(archive/'deployment.csv')
    true=pd.read_csv(archive/'oracle.csv')
    lock=json.loads((archive/'selection_lock.json').read_text())
    curves=pd.read_csv(archive/'curves.csv');out=[]
    for row in deploy.itertuples():
        choice=lock['choices'][f'{row.condition}-{row.k}-{row.protocol}']
        assert row.d==choice['ridge_cal_width']
        sel=lock['lambda_grid'][choice['ridge_global']]
        for family,loss in [(row.first,row.loss1),(row.second,row.loss2)]:
            sub=curves[(curves.family==family)&(curves.k==row.k)&(curves.condition==row.condition)&(curves.protocol==row.protocol)&(curves.method==row.method)&(curves.d==row.d)]
            assert len(sub)==1 and abs(sub['median'].iloc[0]-loss)<1e-12
            ent=true[(true.family==family)&(true.k==row.k)].bayes.item()
            out.append(dict(condition=row.condition,k=row.k,protocol=row.protocol,d=row.d,ridge=sel,family=family,loss=loss,entropy=ent))
    sf=gain(pd.DataFrame(out));save(sf,'f_strong_families')
    save(gain(sf.groupby(['condition','k','protocol','d','ridge'])[['loss','entropy']].mean().reset_index()),'f_strong_summary')
if __name__=='__main__': summarize()

