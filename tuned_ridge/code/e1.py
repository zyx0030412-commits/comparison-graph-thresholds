"""Calibration and locked heldout evaluation using benchmark B features and solver."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
B = WS.parent / "frozen_benchmark"
sys.path.insert(0, str(B / "code"))
os.chdir(B)
from design import GRID, RIDGES, PROTOCOLS, addresses
from outcome import training, array, labels, test_pairs, fit, geometry

P = ["smooth", "raw8", "hard"]
L = [0.] + [10.**k for k in range(-6, 2)]
lock = WS / "results/e1_lock.json"

def task(args):
    phase, name, idx, seed, family = args
    path = WS / f"data/{phase}_{name}_{seed}_{family}.npz"
    if path.exists():
        return
    cal = phase in ("cal", "check")
    orig = "cal" if cal else "heldout"
    A, aa, bb = training("raw", seed, idx, family)
    t = array(f"{'cal' if cal else 'eval'}_teacher.npy")
    ys = labels(seed, idx, t, aa, bb)
    ext = np.setdiff1d(np.arange(96), idx) if cal else np.arange(288,384)
    tests = test_pairs(array(f"raw_{seed}_{'cal' if cal else 'eval'}.npy"), t, idx, ext,
                       array("order.npy")[seed,idx], family, aa, bb)[:2]
    selection = None if cal else json.loads(lock.read_text())
    conditions = len(L) if cal else 3
    outs = [np.full((3,conditions,len(GRID),len(xs)),np.nan) for xs, _ in tests]
    with np.load(B / f"data/{orig}_fits/{name}_{seed}_{family}_raw.npz") as f:
        refs = [f[z] for z in ["same_new","new_prompt"]]
    maxdiff = 0.
    for j,d in enumerate(GRID):
        geom = None
        for i,p in enumerate(P):
            vals = L if cal else [0.,selection[p]["global"],selection[p]["width"][j]]
            for lam in sorted(set(vals)):
                k = [h for h,v in enumerate(vals) if v==lam]
                if phase=="check" and lam!=1e-4:
                    continue
                if lam in RIDGES and phase!="check":
                    for out,ref in zip(outs,refs):
                        out[i,k,j] = ref[PROTOCOLS.index(p), RIDGES.index(lam), j]
                    continue
                if geom is None:
                    geom = geometry(A[:,:d])
                w,obj,_,c = fit(geom,ys[p],lam,tol=1e-9)
                w,obj2,grad,_ = fit(geom,ys[p],lam,tol=1e-10,limit=160,start=c)
                assert abs(obj-obj2)<1e-7 and grad<1e-7
                for (X,y),out,ref in zip(tests,outs,refs):
                    z = X[:,:,:d] @ w
                    risk = (np.logaddexp(0,z)-y*z).mean(1)
                    out[i,k,j] = risk
                    if phase=="check":
                        maxdiff = max(maxdiff,abs(risk-ref[PROTOCOLS.index(p),RIDGES.index(lam),j]).max())
    if phase=="check":
        assert maxdiff<1e-7, maxdiff
        print("cal parity max",maxdiff,flush=True)
        return
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f,same_new=outs[0],new_prompt=outs[1])
    tmp.replace(path)

def main():
    phase=sys.argv[1]
    jobs=[(phase,*a) for a in addresses(phase)]
    if phase=="cal":
        task(("check",*next(addresses("cal"))))
    with ProcessPoolExecutor(6) as pool:
        for i,_ in enumerate(pool.map(task,jobs),1):
            if i%6==0: print(phase,i,len(jobs),flush=True)
    if phase=="cal":
        agg=[]
        for _,name,idx,s,f in jobs:
            with np.load(WS/f"data/cal_{name}_{s}_{f}.npz") as store:
                agg.append(store["new_prompt"].mean(-1))
        score=np.mean(agg,axis=0)
        score[~np.isfinite(score)]=np.inf
        out={"utc":datetime.now(timezone.utc).isoformat(),"grid":GRID}
        for i,p in enumerate(P):
            out[p]={"global":L[np.argmin(score[i].mean(-1))],
                    "width":[L[j] for j in score[i].argmin(0)]}
        with lock.open("x") as f: json.dump(out,f,indent=2)
        np.save(WS/"data/calibration_scores.npy",score)
if __name__=="__main__":
    main()
