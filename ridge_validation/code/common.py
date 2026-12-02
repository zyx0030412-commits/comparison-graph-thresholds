from pathlib import Path
import sys
import json
import numpy as np
from scipy.special import expit

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS.parent / "frozen_benchmark/code"))
from design import GRID, NEW, blocks
from conditions import training, array
import os
os.chdir(WS.parent/"frozen_benchmark")
from outcome import labels
from fit import fit, separation, geometry

L = np.array([0.] + [10.**k for k in range(-6, 2)])
Q = {'4C3':192, 'C12':264, 'C3C9':240}
PROT = ['smooth', 'hard']
RULE = ['edge', 'response', 'prompt']
MODES = ['width', 'global']
SPLITS = ['same_new','new_prompt']
STUDIES = [(f,b,s) for f in Q for b in range(8) for s in range(3)]
ARC = WS.parent/"tuned_ridge/data"
RES = WS/'results'

def training_data(f,b,s):
    idx = np.arange(96+b*24,120+b*24)
    A, aa, bb = training('raw',s,idx,f)
    yy = labels(s,idx,array('eval_teacher.npy'),aa,bb)
    return idx,A,aa,bb,[yy[p] for p in PROT]

def targets(seed,idx,cal=False):
    suffix = 'cal' if cal else 'eval'
    t, Z = array(f'{suffix}_teacher.npy'), array(f'raw_{seed}_{suffix}.npy')
    a,b = NEW.T
    return (Z[idx[:,None],a]-Z[idx[:,None],b],
            expit(t[idx[:,None],a]-t[idx[:,None],b]))

def solve(g,y,lam,start=None):
    w,v,grad,c = fit(g,y,lam,tol=1e-9,start=start)
    w,next_loss,grad,c = fit(g,y,lam,tol=1e-10,limit=160,start=c)
    if not (abs(v-next_loss)<1e-7 and grad<1e-7):
        raise ArithmeticError((v,next_loss,grad))
    return w,c

def loss(z,y):
    return np.logaddexp(0.,z)-y*z

def shard(phase,job):
    f,b,s=job
    return WS/'data'/phase/f'{f}_{b}_{s}.npz'

def atomic(path,**items):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as fh:
        np.savez_compressed(fh,**items)
    tmp.replace(path)

