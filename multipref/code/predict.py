"""Pre-evaluation forecasts. No test/heldout target loader."""
import csv
import sys
from scipy.special import expit
from design import *
from inference import peak
from fit import separation
import cones

def check(model):
    assert read(R/f'parity_{model}.json')['passed']
    x=read(R/'splits.json')
    assert len({g['p'] for g in x})==len(x)
    flat=[v for g in x for v in g['node_hashes']]
    assert len(set(flat))==len(flat)
    tab={g['index']:g for g in read(DATA/'development.json')}
    Z,ptr,lp=projected(model,0)
    ids=blocks('caltrain')[0]
    checks={}
    for f,q in [('low',20),('high',24)]:
        edges=block_edges(ids,0,f)
        g=graph_info(edges); A=design(Z,ptr,edges)
        assert (g['q'],g['m'],g['n'])==(q,24,32) and np.linalg.matrix_rank(A)==q
        assert len(set(edges))==24 and all(a<b for i,a,b in edges)
        y=training_labels(tab,edges,0,'soft')
        hard=training_labels(tab,edges,0,'hard')
        assert np.isin(hard,[0,1]).all() and ((0<=y)&(y<=1)).all()
        w,G,gap=fitted(A,y,6)
        z=A[:,:6]@w
        ce=-np.mean(y*np.log(expit(z))+(1-y)*np.log(expit(-z)))
        assert abs(ce-np.mean(np.logaddexp(0,z)-y*z))<1e-10
        checks[f]=dict(q=q,grad=G,gap=gap,ce_parity=abs(ce-np.mean(np.logaddexp(0,z)-y*z)))
    assert separation(np.array([[1.,-1.,0.],[0.,1.,-1.],[-1.,0.,1.]]),np.ones(3))=='finite'
    assert separation(np.eye(3),np.ones(3))=='full'
    votes=np.array([1.,0.,.5,1.])
    assert votes.mean()==.625 and (1-votes).mean()==.375
    return dict(passed=True,utc=utc(),details=checks,unique_responses=len(flat))
def main(model):
    put(R/f'check_{model}.json',check(model))
    if not (R/'cones.json').exists(): put(R/'cones.json',cones.run())
    info=read(R/'cones.json')['families']
    dev=read(DATA/'development.json')
    train={g['index']:g for g in dev if g['split']=='caltrain'}
    val=[g for g in dev if g['split']=='calval']
    risks=np.empty((2,2,2,3,len(GRID),len(val))) # family,protocol,block,seed,d,p
    for s in range(3):
        Z,ptr,lp=projected(model,s)
        ev=evaluation(val,Z,ptr,s,'soft')
        for b,ids in enumerate(blocks('caltrain')):
            for fi,f in enumerate(FAMILIES):
                es=block_edges(ids,s,f); A=design(Z,ptr,es)
                for k,protocol in enumerate(PROTOCOLS):
                    y=training_labels(train,es,s,protocol)
                    for j,d in enumerate(GRID):
                        w,*_=fitted(A,y,d)
                        risks[fi,k,b,s,j]=score(ev,w)
    cal={}
    for fi,f in enumerate(FAMILIES):
        for k,protocol in enumerate(PROTOCOLS):
            cal[f+'_'+protocol]=peak(risks[fi,k])
    put(R/f'calibration_{model}.json',cal)
    forecasts=[]; reference=[]; layouts=[]
    for s in range(3):
        Z,ptr,lp=projected(model,s)
        for b,ids in enumerate(blocks('heldout')):
            for f in FAMILIES:
                es=block_edges(ids,s,f)
                g=graph_info(es)
                assert (g['m'],g['n'],g['q'])==(24,32,info[f]['q'])
                A=design(Z,ptr,es)
                loc,trace,uncovered=han(Z,ptr,lp,ids,A)
                reference.append(dict(seed=s,block=b,family=f,peak=loc,trace=trace,uncovered=uncovered))
                layouts.append(dict(seed=s,block=b,family=f,edges=es,**g))
                for protocol in PROTOCOLS:
                    # Nearest reach maps uniquely to the matching calibration topology.
                    reachs={cf:graph_info(block_edges(ids,s,cf))['reach'] for cf in FAMILIES}
                    nearest=min(FAMILIES,key=lambda cf:(abs(g['reach']-reachs[cf]),info[cf]['q'],cf))
                    forecasts.append(dict(seed=s,block=b,family=f,protocol=protocol,rank=g['q'],
                        pairs=g['m'],nodes=g['n'],cone=info[f]['peak'],connectivity=cal[nearest+'_'+protocol]['peak'],han=loc))
    put(R/f'forecasts_{model}.json',forecasts)
    put(R/f'han_{model}.json',reference)
    put(R/'layouts.json',layouts)
    print('ready',model,flush=True)
if __name__=='__main__':main(sys.argv[1])

