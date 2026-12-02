from common import *
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import hashlib

# condition order: width edge,response,prompt,cal; global edge,response,prompt,cal; zero.
CONDITIONS=[(mode,rule) for mode in MODES for rule in [*RULE,'cal']] + [('zero','zero')]

def run(job):
    path=shard('risk',job)
    if path.exists():
        return
    f,b,s=job
    idx,A,aa,bb,Y=training_data(f,b,s)
    tests=[targets(s,g) for g in (idx,np.arange(288,384))]
    lock=json.loads((WS.parent/'tuned_ridge/results/e1_lock.json').read_text())
    with np.load(shard('selection',job)) as z:
        chosen=z['chosen']
    lj=np.zeros((2,len(CONDITIONS),len(GRID)),int)
    for k,(mode,rule) in enumerate(CONDITIONS):
        for i,p in enumerate(PROT):
            if rule in RULE:
                v=chosen[RULE.index(rule),i]
                lj[i,k]=v if mode=='width' else v[GRID.index(240)]
            elif rule=='cal':
                lj[i,k]=np.searchsorted(L,lock[p][mode])
    outs=[np.full((*lj.shape,len(X)),np.nan) for X,_ in tests]
    with np.load(ARC/f'heldout_b24_{b}_{s}_{f}.npz') as z:
        for out,split in zip(outs,SPLITS):
            archived=z[split]
            for i,h in [(0,0),(1,2)]:
                for k,a in [(3,2),(7,1),(8,0)]:
                    if k!=8 or i==0:
                        out[i,k]=archived[h,a]
    maxdiff=0.
    for j,d in enumerate(GRID):
        g=geometry(A[:,:d])
        for i,y in enumerate(Y):
            # Fit every selected CV value on the whole training block. Reuse that fit across rules.
            cv_idx=np.array([0,1,2,4,5,6])
            for h in np.unique(lj[i,cv_idx,j]):
                if i==1 and h==0 and separation(g[0],y)!='finite':
                    continue
                w,_=solve(g,y,L[h])
                matches=cv_idx[lj[i,cv_idx,j]==h]
                for (X,target),out in zip(tests,outs):
                    val=loss(X[:,:,:d]@w,target).mean(1)
                    out[i,matches,j]=val
                    for ref in (3,7,8):
                        if (ref!=8 or i==0) and lj[i,ref,j]==h:
                            maxdiff=max(maxdiff,float(np.max(abs(val-out[i,ref,j]))))
    atomic(path,selected=lj,same_new=outs[0],new_prompt=outs[1],maxdiff=maxdiff)

def main():
    receipt=json.loads((RES/'selection_lock.json').read_text())
    digest=hashlib.sha256()
    for job in STUDIES:
        digest.update(shard('selection',job).read_bytes())
    assert digest.hexdigest()==receipt['sha256']
    print('opening',datetime.now(timezone.utc).isoformat(),flush=True)
    with ProcessPoolExecutor(12) as pool:
        for n,_ in enumerate(pool.map(run,STUDIES),1):
            if n%12==0:
                print(n,len(STUDIES),flush=True)
if __name__=='__main__':
    main()

