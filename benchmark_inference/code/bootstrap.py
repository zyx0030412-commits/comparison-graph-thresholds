"""Re-select the full-grid maximizer in each paired outer sample; nested F.2 shoulder test."""
from pathlib import Path
import numpy as np
import pandas as pd
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
B=2000
def nested(z,rng):
    # z axes: block occurrence, all retained seeds, two shoulders, prompt occurrence.
    nb,ns,_,p=z.shape
    if np.any(np.median(z.mean(-1),axis=(0,1))<.02): return False
    if ((z.min(-1)>0).sum(1)>ns/2).all(): return True
    # Random numbers shared across the two shoulders and all seeds.
    values=[]
    for _ in range(0,B,100):
        blocks=rng.integers(nb,size=(100,nb))
        prompts=rng.integers(p,size=(100,nb,p))
        sampled=z[blocks[:,:,None,None,None],np.arange(ns)[None,None,:,None,None],
                  np.arange(2)[None,None,None,:,None],prompts[:,:,None,None,:]]
        values.append(np.median(sampled.mean(-1),axis=(1,2)))
    return bool(np.quantile(np.concatenate(values),.025,axis=0).min()>0)
def analyze(z,g,q,rng,inner,scope,block,seed):
    nb,ns,nw,p=z.shape
    out=[]
    # Reshape for all-seed/all-width paired prompt averages by batched matrix products.
    for _ in range(B//50):
        blocks=rng.integers(nb,size=(50,nb))
        ids=rng.integers(p,size=(50,nb,p))
        weights=np.stack([np.bincount(v,minlength=p) for v in ids.reshape(-1,p)]).reshape(50,nb,p)/p
        means=(z.reshape(nb,ns*nw,p)[blocks]@weights[:,:,:,None]).reshape(50,nb,ns,nw)
        js=np.median(means,axis=(1,2)).argmax(-1)
        for i,j in enumerate(js):
            peak=0
            if 1<j<nw-2:
                deltas=z[:,:,j,None,:]-z[:,:,[j-2,j+2],:]
                selected=deltas[blocks[i]]
                zz=np.take_along_axis(selected,ids[i,:,None,None,:],axis=3)
                if nested(zz,inner):peak=g[j]
            out.append((int(g[j]),int(peak)))
    return [dict(scope=scope,block=block,seed=seed,q=q,candidate=a,peak=b,count=n,probability=n/B)
            for (a,b),n in sorted(Counter(out).items())]
def check():
    x=np.ones((2,3,2,24))
    rng=np.random.default_rng(4)
    assert nested(x,rng)
    assert not nested(.01*x,rng)
    # Every third seed negative; strict-majority support proves both limits.
    x[:,0]=-x[:,0]; assert nested(x,rng)
    y=np.ones((1,1,2,24));y[:,:,:,0]=-.1
    assert nested(y,rng)
    y[:,:,:,0]=-22.
    assert not nested(y,rng)
if __name__=='__main__':
    check()
    print('A synthetic PASS',flush=True)
    with np.load(ROOT/'tmp/a_risks.npz') as f:
        z=f['risk']; g=f['grid']; fam=f['families']
    rows=[]
    for i,(name,q) in enumerate(zip(fam,[192,264,240])):
        scopes=[('family',-1,-1,z[i])]
        for b in range(8):
            scopes.append(('block',b,-1,z[i,b:b+1]))
            for s in range(3):scopes.append(('instance',b,s,z[i,b:b+1,s:s+1]))
        for scope,b,s,x in scopes:
            key=[51001,i,b+1,s+1]
            result=analyze(x,g,q,np.random.default_rng(key),np.random.default_rng(key+[1]),scope,b,s)
            rows.extend(dict(family=name,**v) for v in result)
        print(name,'done',flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results/a_distributions.csv',index=False)

