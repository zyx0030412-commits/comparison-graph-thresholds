"""Training graph inputs shared by pre-label forecasts and model fits."""
from functools import lru_cache
import numpy as np
from design import D, edges


@lru_cache(maxsize=8)
def array(name):
    return np.load(D/name,mmap_mode="r")


def training(view,seed,idx,family):
    a,b=edges(family)
    order=array("order.npy")[seed,idx]
    aa,bb=order[:,a],order[:,b]
    X=array(f"{view}_{seed}_train.npy")
    A=X[idx[:,None],aa]-X[idx[:,None],bb]
    return A.reshape(-1,A.shape[-1]),aa,bb


def budget_idx(seed,idx):
    rng=np.random.default_rng([83100+seed,int(idx[0]),len(idx),8])
    return np.sort(rng.choice(12*len(idx),12*len(idx)//8,replace=False))

