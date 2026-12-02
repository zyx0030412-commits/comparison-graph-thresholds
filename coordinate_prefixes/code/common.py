"""Frozen design and numerical routines shared by calibration and test."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
import numpy as np
from scipy.special import expit

WS = Path(__file__).resolve().parents[1]
B = WS.parent / "frozen_benchmark"
sys.path.insert(0, str(B / "code"))
from design import edges, FAMILIES, NEW, CAL_ALL, GRID as benchmark_GRID
from fit import geometry, fit
from outcome import labels
from evaluate import samples

GRID = sorted(set(benchmark_GRID) | {191,193,228,239,241,263,265})
LAM = [0.] + [10.**i for i in range(-6,2)]
STEPS = [0] + [2**i for i in range(11)]
KS = [16,64]
PROT = ["smooth","raw8","hard"]
Q = {"4C3":192,"C12":264,"2C6":240,"C3C9":240}
DATA = WS/"data"
RES = WS/"results"

def utc():
    return datetime.now(timezone.utc).isoformat()

def dump(path, obj, exclusive=False):
    with path.open("x" if exclusive else "w") as f:
        json.dump(obj, f, indent=2, allow_nan=False)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def ordered_edges(idx, seed, family):
    order = np.load(B/"data/design/order.npy", mmap_mode="r")[seed,idx]
    a,b = edges(family)
    return order[:,a],order[:,b]

def diff(Z, idx, a, b):
    return Z[idx[:,None],a] - Z[idx[:,None],b]

def eval_features(Z, ids):
    return diff(Z, ids, *NEW.T)

def score(X, w, prob):
    z = X @ w
    return (np.logaddexp(0,z) - prob*z).mean(axis=1)

def stable_fit(g, y, lam, start=None):
    w,obj,_,c = fit(g,y,lam,tol=1e-9,start=start)
    w,refined,grad,c = fit(g,y,lam,tol=1e-10,limit=160,start=c)
    if grad >= 1e-7 or abs(refined-obj) >= 1e-7:
        raise ArithmeticError("Newton objective or gradient failed stability check")
    return w, c

def get_shards(cal):
    paths = sorted((B/"data/rollouts").glob("*.npy"))
    assert len(paths)==384 and all(int(p.name.split("_")[0])==i for i,p in enumerate(paths))
    x = np.stack([np.load(p) for p in (paths[:96] if cal else paths)]).astype(float)
    assert x.shape == (96 if cal else 384,16,896) and np.isfinite(x).all()
    return x

def transform(x, t):
    x = (x-t["center"])/t["rms"]
    pca = x @ t["basis"][:,:max(GRID)]
    raw = x[:,:,t["raw_order"][:max(GRID)]]
    scores = np.stack([pca[:,:,:k] @ t["coef"][:k] / t["margin_sd"][i] for i,k in enumerate(KS)])
    return pca, raw, scores

def prep(cal):
    x = get_shards(cal)
    if cal:
        xc=x.reshape(-1,896)
        center=xc.mean(0)
        xc=xc-center
        rms=np.sqrt(np.mean(xc**2))
        xc/=rms
        cov=xc.T@xc/len(xc)
        e,v=np.linalg.eigh(cov)
        e,v=e[::-1],v[:,::-1]
        v=v*np.sign(v[np.abs(v).argmax(axis=0),np.arange(v.shape[1])])
        order=np.argsort(-cov.diagonal(),kind="stable")
        signs=np.random.default_rng(20261127).choice([-1.,1.],64)
        # Factor 1/sqrt(k) cancels under subsequent unit margin-SD normalization.
        coef=signs/np.sqrt(e[:64])
        pc=(xc @ v[:,:64]).reshape(96,16,64)
        sig=np.stack([pc[:,:,:k]@coef[:k] for k in KS])
        sd=(sig[:,:,CAL_ALL[:,0]]-sig[:,:,CAL_ALL[:,1]]).std(axis=(1,2))
        assert np.all(np.diff(e)<=0) and np.all(np.diff(np.diag(cov)[order])<=0)
        assert np.max(abs(v.T @ v - np.eye(896)))<1e-11
        assert np.max(abs(np.var(pc.reshape(-1,64),0)-e[:64]))<1e-10
        np.savez(DATA/"transform.npz",center=center,rms=rms,basis=v,raw_order=order,coef=coef,margin_sd=sd,eig=e)
    with np.load(DATA/"transform.npz") as t:
        p,r,scores=transform(x,t)
    key="cal" if cal else "all"
    for tag,z in (("PCA",p),("Raw",r),("scores",scores)):
        if not cal:
            cz = np.load(DATA/f"cal_{tag}.npy",mmap_mode="r")
            assert np.max(abs((z[:,:96] if tag=="scores" else z[:96])-cz))<1e-10
        np.save(DATA/f"{key}_{tag}.npy",np.ascontiguousarray(z))
