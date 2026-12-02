"""Control design, benchmark-wide sufficient ridge and grid-averaged risks."""
from bench import *
def main():
    lp_table=pd.read_csv(benchmark/'results/observed_separation.csv').query("protocol=='hard'").set_index(['family','block','seed'])
    c=[]
    for name,idx,s,f in addresses('heldout'):
        b=int(name.split('_')[1])
        with np.load(f'data/heldout_fits/{name}_{s}_{f}_raw.npz') as z:
            sep=z['separation'][2]
            failed=np.all(np.isnan(z['same_new'][2,0]),axis=1)
            finite=np.all(np.isfinite(z['same_new'][2,0]),axis=1)
        assert np.array_equal(failed,sep!=0) and np.array_equal(finite,sep==0)
        j=np.where(failed)[0][0]; assert np.all(failed[j:]) and lp_table.loc[f,b,s].first_recession==G[j]
        c.append(dict(family=f,block=b,seed=s,previous_grid_width=G[j-1],first_undefined=G[j],
                      undefined_widths=' '.join(map(str,G[failed]))))
    dest('c_undefined_96',c)
    rows=[]
    mm=pd.read_csv(RES/'e_instances.csv').groupby('protocol').M.max()
    for f,b,s in product(Q,range(8),range(3)):
        idx=np.arange(96+b*24,120+b*24); q=Q[f]
        A,aa,bb=training('raw',s,idx,f)
        ys=labels(s,idx,array('eval_teacher.npy'),aa,bb)
        tests=dict(same_new=testarrays(s,idx),new_prompt=testarrays(s,np.arange(288,384)))
        with np.load(ridge_validation/f'data/risk/{f}_{b}_{s}.npz') as cv:
            tuned={split:cv[split][:,7].mean(-1) for split in tests}
        for j,d in enumerate(G):
            gg=geometry(A[:,:d])
            for i,p in enumerate(('smooth','hard')):
                y=ys[p]; M=np.linalg.norm(A.T@(y-.5))/len(A)
                for tau in (.02,.05):
                    for rule,upper in [('per-instance',M),('shared',mm[p])]:
                        lam=upper/(2*np.sqrt(tau));w,_,grad,_=fit(gg,y,lam,tol=1e-10)
                        assert grad<1e-7
                        for split,(X,pr) in tests.items():
                            rr=risk(X,pr,w)
                            rows.append(dict(family=f,block=b,seed=s,protocol=p,width=d,q=q,tau=tau,rule=rule,split=split,
                                             lam=lam,risk=rr,tuned=tuned[split][i,j],delta=rr-tuned[split][i,j]))
    t=pd.DataFrame(rows)
    dest('e_grid_summary',t.groupby(['protocol','tau','rule','split','width'])[['lam','risk','tuned','delta']].mean().reset_index().to_dict('records'))
    t=t[t.width==t.q]
    dest('e_shared_q',t.groupby(['protocol','tau','rule','split'])[['lam','risk','tuned','delta']].mean().reset_index().to_dict('records'))
if __name__=='__main__':
    dev();main()

