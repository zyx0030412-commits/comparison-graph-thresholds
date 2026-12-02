"""Evaluate fitted heads on held-out votes."""
import csv
from collections import Counter
from design import *
from fit import separation

TARGETS=['human','human_single','uf','uf_overall']
def run(model):
    heldout={g['index']:g for g in read(DATA/'heldout_labels.json')}
    test=read(DATA/'test_labels.json')
    h=[g for g in test if g['source']=='human']; u=[g for g in test if g['source']=='uf']
    risks={k:np.empty((2,2,12,3,len(GRID),len(h) if k.startswith('human') else len(u))) for k in TARGETS}
    lp_rows=[]; check=Counter(); ledger=[]
    with (R/f'lp_{model}.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['family','block','seed','d','status'])
        for s in range(3):
            Z,ptr,lp=projected(model,s)
            targets=[evaluation(rows,Z,ptr,s,kind) for rows,kind in [(h,'soft'),(h,'single'),(u,'soft'),(u,'overall')]]
            for b,ids in enumerate(blocks('heldout')):
                for fi,f in enumerate(FAMILIES):
                    es=block_edges(ids,s,f); A=design(Z,ptr,es)
                    for k,protocol in enumerate(PROTOCOLS):
                        y=training_labels(heldout,es,s,protocol)
                        ledger.extend([dict(family=f,protocol=protocol,block=b,seed=s,prompt=i,a=a,b=b2,
                                           y=float(v)) for (i,a,b2),v in zip(es,y)])
                        for j,d in enumerate(GRID):
                            w,grad,gap=fitted(A,y,d)
                            check['fits']+=1
                            check['max_gradient']=max(check['max_gradient'],grad)
                            check['max_objective_gap']=max(check['max_objective_gap'],gap)
                            if protocol=='hard':
                                U=geometry(A[:,:d])[0]
                                state=separation(U,y)
                                writer.writerow([f,b,s,d,state])
                            for (name,r),e in zip(risks.items(),targets):
                                r[fi,k,b,s,j]=score(e,w)
    np.savez_compressed(DATA/f'risks_{model}.npz',**risks)
    put(R/f'fits_{model}.json',dict(utc=utc(),**check))
    if not (R/'training_votes.csv').exists():
        with (R/'training_votes.csv').open('w',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=ledger[0]); wr.writeheader();wr.writerows(ledger)
        with (R/'test_aggregates.csv').open('w',newline='') as f:
            wr=csv.writer(f);wr.writerow(['source','index','a','b','votes_or_criteria','ties','soft','overall','draw0','draw1','draw2'])
            for g in test:
                for e in g['edges']:
                    a,b=e['a'],e['b']
                    wr.writerow([g['source'],g['index'],a,b,len(e['v']),e['v'].count(.5),e['soft'],e['overall'],
                        *[rng_edge(s,g['p'],a,b).choice(e['v']) for s in range(3)]])
    print('fits complete',model,dict(check),flush=True)
if __name__ == "__main__":
    for model in ("05","15"):
        run(model)
