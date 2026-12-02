import numpy as np
from common import GRID

def peak(risks):
    # block x seed x dimension x prompt. Synchronous independent cluster draws.
    curve=np.median(risks.mean(-1),axis=(0,1))
    j=int(np.argmax(curve))
    delta=risks[:,:,j,None,:]-risks[:,:,[0,-1],:]
    point=np.median(delta.mean(-1),axis=(0,1))
    rng=np.random.default_rng(224245)
    b,s,_,p=risks.shape
    boot=[]
    for _ in range(2000):
        ib=rng.integers(b,size=b); js=rng.integers(s,size=s); ip=rng.integers(p,size=p)
        sampled=delta[ib[:,None],js,:]
        boot.append(np.median(np.take(sampled,ip,axis=-1).mean(-1),axis=(0,1)))
    lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
    is_peak=0<j<len(GRID)-1 and np.all(point>=.02) and np.all(lo>0)
    return dict(curve=curve,candidate=int(GRID[j]),peak=int(GRID[j]) if is_peak else None,
                left=[point[0],lo[0],hi[0]],right=[point[1],lo[1],hi[1]])

