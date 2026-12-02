"""prism personal-head nulls with a development-only ridge lock."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
source=WS.parent/"prism"
os.chdir(source)
sys.path.insert(0,str(source/"code"))
from heads import *
from graphs import graph
sys.path.append(str((WS.parent / "frozen_benchmark") / "code"))
from fit import separation

train,users,Z,_,temp,pop=context("05")
lock=WS/"results/e3_lock.json"

def risk(trainrows,y,rows,ey,lam):
    loss=np.zeros(len(GRID))
    for z in Z:
        A=matrix(z,trainrows)
        E=matrix(z,rows)
        for j,d in enumerate(GRID):
            w,_=fit(A[:,:d],y,0.,lam)
            loss[j]+=ce(E[:,:d]@w,ey).mean()/2
    return loss

def onset(A,y):
    lo,hi=-1,len(GRID)
    while hi-lo>1:
        mid=(lo+hi)//2
        if separation(geometry(A[:,:GRID[mid]])[0],y)=="finite":lo=mid
        else:hi=mid
    return None if hi==len(GRID) else int(GRID[hi])

def cal():
    dev=obj(D/"dev_test.json")
    assert len(dev)==32
    u=next(iter(dev))
    rs,y=edges(train[u],"H",temp)
    er,ey=edges(dev[u],"H",temp)
    old=curves(train[u],dev[u],"H",Z,temp,pop)[0][0]
    new=risk(rs,y,er,ey,.0001)
    diff=float(np.max(abs(old-new)))
    oldpeak=next(row["obs"][0] for row in obj(R/"calibration_05.json")["development"] if row["u"]==u and row["protocol"]=="H")
    assert diff<1e-7 and peak(new)==oldpeak
    chosen=None
    records={}
    for lam in [.01,.1,1.,10.,100.,1000.,10000.]:
        vals=[]
        for u in sorted(dev):
            vals.append(risk(*edges(train[u],"H",temp),*edges(dev[u],"H",temp),lam))
        med=np.median(vals,axis=0)
        records[str(lam)]=med.tolist()
        if np.all(np.diff(med)>=0) or np.all(np.diff(med)<=0):
            chosen=lam
            break
    with lock.open("x") as f:
        json.dump(dict(utc=datetime.now(timezone.utc).isoformat(),parity=diff,chosen=chosen,
                       finite_control=chosen if chosen is not None else 10.,dev_curves=records),f,indent=2)
    print("dev lock",chosen,flush=True)

def user_job(args):
    ix,u,held_out,ctl=args
    rs,real=edges(train[u],"H",temp)
    er,ey=edges(held_out,"H",temp)
    curveset=[]
    rows=[]
    for perm in range(-1,5):
        y=real
        rec=dict(index=ix,perm=perm,n_test=len(ey))
        if perm>=0:
            flip=np.random.default_rng([20261123,perm,ix]).integers(0,2,size=len(y))
            y=np.where(flip,1-y,y)
            ons=[onset(matrix(z,rs),y) for z in Z]
            t=float(np.median(ons)) if None not in ons else None
            g=graph(oriented(rs,y),True)[-1]
            rec.update(onsets=ons,lp=t,graph=near(g) if g is not None else None)
        vals=risk(rs,y,er,ey,ctl if perm<0 else 1e-4)
        obs=peak(vals)
        rec["peak"]=obs
        if perm>=0:
            for k in ("lp","graph"):rec[k+"_error"]=error(rec[k],obs)
        rows.append(rec)
        curveset.append(vals)
    return rows,curveset

if __name__=="__main__":
    if sys.argv[1]=="cal":cal()
    else:
        ctl=json.loads(lock.read_text())["finite_control"]
        test=obj(D/"heldout_test.json")
        assert len(test)==128 and not set(test)&set(obj(D/"dev_test.json"))
        rows=[]
        curve_by_user=[]
        with ProcessPoolExecutor(4) as pool:
            for group,vals in pool.map(user_job, ((ix,u,test[u],ctl) for ix,u in enumerate(sorted(test)))):
                rows.extend(group);curve_by_user.append(vals)
        put(WS/"results/e3_users.json",rows)
        np.savez_compressed(WS/"data/e3_curves.npz",curves=curve_by_user)
        print("heldout users",len(curve_by_user))
