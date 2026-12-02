from common import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime,timezone
import hashlib
import csv
from functools import lru_cache

FOLDS=WS/'data/folds'
def fold_ids(n,rng):
    ids=np.empty(n,dtype=np.int16)
    for k,subset in enumerate(np.array_split(rng.permutation(n),5)):
        ids[subset]=k
    return ids

def partition(aa,bb,b,s,rule,k):
    n=len(aa)
    a=(aa+12*np.arange(n)[:,None]).ravel()
    v=(bb+12*np.arange(n)[:,None]).ravel()
    rng=np.random.default_rng([48051,b,s,rule])
    if rule==0:
        val=fold_ids(len(a),rng)==k
    elif rule==1:
        nf=fold_ids(n*12,rng)
        val=(nf[a]==k)|(nf[v]==k)
    else:
        val=np.repeat(fold_ids(n,rng)==k,12)
    seen=np.zeros(n*12,dtype=bool)
    seen[a[~val]]=True
    seen[v[~val]]=True
    counts=np.bincount(seen[a[val]].astype(int)+seen[v[val]],minlength=3)
    assert counts.sum()==val.sum()
    assert rule!=1 or counts[2]==0
    assert rule!=2 or counts[0]==val.sum()
    return val,np.r_[(~val).sum(),val.sum(),counts]

def fold_path(job,r,k):
    f,b,s=job
    return FOLDS/f'{f}_{b}_{s}_{r}_{k}.npz'

@lru_cache(maxsize=3)
def train_cached(f,b,s):
    return training_data(f,b,s)

def fit_fold(task):
    job,r,k=task
    path=fold_path(job,r,k)
    if path.exists():
        return
    f,b,s=job
    idx,A,aa,bb,Y=train_cached(f,b,s)
    val,counts=partition(aa,bb,b,s,r,k)
    At,Av=A[~val],A[val]
    yt,yv=[y[~val] for y in Y],[y[val] for y in Y]
    gs={}
    def geom(j):
        if j not in gs:
            gs[j]=geometry(At[:,:GRID[j]])
        return gs[j]
    # Recession is monotone in nested column spaces. Binary search on the actual grid.
    lo,hi=-1,len(GRID)
    while hi-lo>1:
        j=(lo+hi)//2
        if separation(geom(j)[0],yt[1])=='finite':
            lo=j
        else:
            hi=j
    scores=np.full((2,len(GRID),len(L)),np.inf)
    for j,d in enumerate(GRID):
        g=geom(j)
        for i,y in enumerate(yt):
            c=None
            for h in range(len(L)-1,-1,-1):
                if i==1 and h==0 and j>=hi:
                    continue
                w,c=solve(g,y,L[h],start=c)
                scores[i,j,h]=loss(Av[:,:d]@w,yv[i]).mean()
        del gs[j]
    assert np.isfinite(scores[:,: ,1:]).all() and np.isfinite(scores[0]).all()
    atomic(path,scores=scores,counts=counts,val_edges=np.flatnonzero(val),first_sep=hi)

def main():
    FOLDS.mkdir(parents=True,exist_ok=True)
    tasks=[(job,r,k) for job in STUDIES for r in range(3) for k in range(5)]
    with ProcessPoolExecutor(12) as pool:
        futures={pool.submit(fit_fold,t):t for t in tasks}
        for n,fu in enumerate(as_completed(futures),1):
            try:
                fu.result()
            except Exception:
                print('failed',futures[fu],flush=True)
                for fut in futures:
                    fut.cancel()
                raise
            if n%30==0:
                print(datetime.now(timezone.utc).isoformat(),n,len(tasks),flush=True)
    records=[]
    digest=hashlib.sha256()
    for job in STUDIES:
        scores=np.empty((3,5,2,len(GRID),len(L)))
        for r in range(3):
            for k in range(5):
                with np.load(fold_path(job,r,k)) as z:
                    scores[r,k]=z['scores']
                    counts=z['counts'].tolist()
                    records.append([*job,RULE[r],k,*counts,int(z['first_sep'])])
        chosen=scores.mean(1).argmin(-1)
        path=shard('selection',job)
        atomic(path,score=scores.mean(1),chosen=chosen)
        digest.update(path.read_bytes())
    with (RES/'fold_counts.csv').open('w',newline='') as fh:
        w=csv.writer(fh)
        w.writerow(['family','block','seed','rule','fold','train','val','seen0','seen1','seen2','first_separated_grid_index_20_if_none'])
        w.writerows(records)
    (RES/'selection_lock.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),folds=len(tasks),files=len(STUDIES),sha256=digest.hexdigest()),indent=2))
if __name__=='__main__':
    main()

