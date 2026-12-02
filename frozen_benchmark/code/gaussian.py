"""Day 1. Run coupled designs and write a resumable row file per replication."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import itertools
import json
import numpy as np
from scipy.special import expit
from graph_math import cycles
from fit import fit, geometry

GRID = [1,4,8,16,32,64,96,128,160,192,208,224,240,248,264,280,304,352,416,528]
FAMILIES = {"4C3":[3]*4,"C12":[12], "2C6":[6,6], "C3C9":[3,9]}

def run(args):
    P, i = args
    out = Path(f"results/gaussian/P{P}_s{81000+i}.csv")
    if out.exists():
        return
    rng = np.random.default_rng([81000+i,P])
    x = rng.normal(size=(P,12,max(GRID)))
    x = np.stack([row[rng.permutation(12)] for row in x])
    t = np.random.default_rng(20261122).choice([-1.,1.],32)/np.sqrt(32)
    node = x[:,:,:32] @ t
    flip = np.stack([rng.choice(12,2,replace=False) for _ in x])
    nodes, weight = np.polynomial.hermite.hermgauss(80)
    weight /= np.sqrt(np.pi)
    stein = 2*(weight @ (expit(2*nodes)*expit(-2*nodes)))
    rows = []
    for family in ("4C3","C12"):
        B = cycles(FAMILIES[family])
        A = (B @ x).reshape(P*12,-1)
        y = (node @ B.T > 0)
        y[np.arange(P)[:,None],flip] ^= True
        y = .2+.6*y.ravel()
        q = P*(12-len(FAMILIES[family]))
        for d in GRID:
            g = geometry(A[:,:d])
            w,obj,grad,c = fit(g,y)
            w2,obj2,grad2,_ = fit(g,y,tol=1e-11,limit=160,start=c)
            if abs(obj2-obj)>1e-7 or grad2>=1e-7:
                raise ArithmeticError("unstable solver")
            norm = np.linalg.norm(w2)
            risk = weight @ np.logaddexp(0,2*norm*nodes)-stein*(w2[:32]@t[:min(32,d)])
            rows.append([P,i,family,q,d,risk,norm,obj2,grad2,g[1][-1],g[1][0]])
    tmp = out.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        wr = csv.writer(f)
        wr.writerow("P,rep,graph,q,d,nll,norm,objective,gradient,smin,smax".split(","))
        wr.writerows(rows)
    tmp.replace(out)

if __name__ == "__main__":
    Path("results/gaussian").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for n,_ in enumerate(pool.map(run,itertools.product([16,24,32],range(100))),1):
            if n%10==0:
                print(n,"/ 300",flush=True)

