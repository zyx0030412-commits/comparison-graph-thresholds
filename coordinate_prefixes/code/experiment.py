"""Calibrate shared hyperparameters or evaluate only the locked paths."""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
from scipy.linalg import null_space
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from common import *
from gd import gd_path

def finite_mle(u, y, aa, bb):
    """Within SCCs all feasible recession logits vanish. Remaining signed logits are nonnegative."""
    n=len(aa)
    a=(aa+12*np.arange(n)[:,None]).ravel()
    b=(bb+12*np.arange(n)[:,None]).ravel()
    i=np.r_[a[y>0],b[y<1]]
    j=np.r_[b[y>0],a[y<1]]
    graph=csr_matrix((np.ones(len(i)),(i,j)),shape=(12*n,12*n))
    _,comp=connected_components(graph,connection="strong")
    eq=comp[a]==comp[b]
    if eq.all():
        return True
    D=u[~eq]*np.sign(y[~eq,None]-.5)
    if eq.any():
        D=D@null_space(u[eq],rcond=1e-11)
    if D.shape[1]==0:
        return True
    # Homogeneity lets us impose a sum of signed edge motions of one.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",OptimizeWarning)
        options=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9)
        for method in ["highs","highs-ipm"]:
            out=linprog(np.zeros(D.shape[1]),A_ub=-D,b_ub=np.zeros(len(D)),A_eq=D.sum(0)[None,:],
                        b_eq=[1.],bounds=(None,None),method=method,options=options)
            if out.status in [0,2]:
                return out.status==2
    raise ArithmeticError(out.message)

def settings(cal,lock,condition,ki,pi,j):
    if cal:
        return list(range(len(LAM))),list(range(len(STEPS)))
    row=lock["choices"][f"{condition}-{KS[ki]}-{PROT[pi]}"]
    return [row["ridge_global"],row["ridge_width"][j]], [row["gd_global"],row["gd_width"][j]]

def worker(job):
    cal,blk,seed,family,condition=job
    phase="cal" if cal else "heldout"
    path=DATA/f"{phase}_{blk}_{seed}_{family}_{condition}.npz"
    if path.exists():
        return
    key="cal" if cal else "all"
    idx=np.arange(blk*24,blk*24+24)+(0 if cal else 96)
    ext=np.setdiff1d(np.arange(96),idx) if cal else np.arange(288,384)
    aa,bb=ordered_edges(idx,seed,family)
    lock=None if cal else json.loads((RES/"selection_lock.json").read_text())
    scales=json.loads((RES/"scale_lock.json").read_text())["chosen"]
    teacher=np.load(DATA/f"{key}_scores.npy",mmap_mode="r")*np.array([v["scale"] for v in scales])[:,None,None]
    if condition=="RP":
        Z=np.load(B/f"data/design/raw_{seed}_eval.npy",mmap_mode="r")
    else:
        Z=np.load(DATA/f"{key}_{condition}.npy",mmap_mode="r")
    X=eval_features(Z,ext)
    p=np.stack([expit(eval_features(t,ext)) for t in teacher])
    A=diff(Z,idx,aa,bb).reshape(-1,Z.shape[-1])
    classes=[labels(seed,idx,t,aa,bb) for t in teacher]
    Y=np.column_stack([c[prot] for c in classes for prot in PROT])
    shape=(2,3,len(GRID))
    if cal:
        ridge=np.full((*shape,len(LAM)),np.nan)
        gd=np.full((*shape,len(STEPS)),np.nan)
    else:
        risk=np.full((2,1 if condition=="RP" else 3,1 if condition=="RP" else 5,len(GRID),len(ext)),np.nan)
    oracle=np.full((2,len(ext)),np.nan)
    bayes=np.stack([score(eval_features(t,ext)[:,:,None],np.ones(1),pr) for t,pr in zip(teacher,p)])
    gs=[geometry(A[:,:d]) for d in GRID]
    ranks=[len(g[1]) for g in gs]
    assert np.array_equal(ranks,np.minimum(GRID,Q[family]))
    for j,(d,g) in enumerate(zip(GRID,gs)):
        test=X[:,:,:d]
        Ad=A[:,:d]
        if not cal and condition=="PCA" and d in KS:
            ki=KS.index(d)
            w,_=stable_fit(g,classes[ki]["oracle"],scales[ki]["oracle_lambda"])
            oracle[ki]=score(test,w,p[ki])
        if condition=="RP":
            for ki,c in enumerate(classes):
                w,_=stable_fit(g,c["smooth"],0.)
                risk[ki,0,0,j]=score(test,w,p[ki])
            continue
        stop_lists=[]
        for ki in range(2):
            for pi in range(3):
                li,si=settings(cal,lock,condition,ki,pi,j)
                stop_lists.append(si)
                lidx=list(li) if cal else ([0] if pi==0 else [])+li
                y=Y[:,3*ki+pi]
                start=None
                for l in sorted(set(lidx),reverse=True):
                    if l==0 and pi and not finite_mle(g[0],y,aa,bb):
                        continue
                    w,start=stable_fit(g,y,LAM[l],start)
                    val=score(test,w,p[ki])
                    if cal:
                        ridge[ki,pi,j,l]=val.mean()
                    else:
                        if pi==0 and l==0:
                            risk[ki,pi,0,j]=val
                        for h,cand in enumerate(li):
                            if l==cand:
                                risk[ki,pi,h+1,j]=val
        needed=sorted(set(i for sl in stop_lists for i in sl))
        for step,W in gd_path(Ad,Y,g[1][0],[STEPS[h] for h in needed]):
            si=STEPS.index(step)
            for ci,(ki,pi) in enumerate(np.ndindex(2,3)):
                if si in stop_lists[ci]:
                    val=score(test,W[:,ci],p[ki])
                    if cal:
                        gd[ki,pi,j,si]=val.mean()
                    else:
                        for h,cand in enumerate(stop_lists[ci]):
                            if si==cand:
                                risk[ki,pi,h+3,j]=val
    with path.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f,**(dict(ridge=ridge,gd=gd) if cal else dict(risk=risk,bayes=bayes,oracle=oracle)),ranks=ranks)
    path.with_suffix(".part").replace(path)

def select():
    choices={}
    for condition in ["PCA","Raw"]:
        arrays=[[],[]]
        for bi in range(4):
            for si in range(3):
                with np.load(DATA/f"cal_{bi}_{si}_2C6_{condition}.npz") as f:
                    for dst,key in zip(arrays,["ridge","gd"]):
                        dst.append(f[key])
        vals=[np.mean(x,axis=0) for x in arrays]
        for ki,pi in np.ndindex(2,3):
            row={}
            for a,name in zip(vals,["ridge","gd"]):
                scores=a[ki,pi].copy()
                scores[~np.isfinite(scores)]=np.inf
                gi=int(scores.mean(0).argmin())
                wi=scores.argmin(1)
                row[name+"_global"]=gi
                row[name+"_width"]=wi.tolist()
                row[name+"_cal_width"]=GRID[int(scores[:,gi].argmin())]
                assert np.isfinite(scores[:,gi]).all() and np.isfinite(scores[np.arange(len(GRID)),wi]).all()
            choices[f"{condition}-{KS[ki]}-{PROT[pi]}"]=row
    dump(RES/"selection_lock.json",dict(utc=utc(),scale_hash=digest(RES/"scale_lock.json"),
        grid=GRID,lambda_grid=LAM,step_grid=STEPS,choices=choices),True)

def sep_check():
    from fit import separation
    pc=np.load(DATA/"cal_PCA.npy",mmap_mode="r")
    idx=np.arange(24)
    aa,bb=ordered_edges(idx,0,"2C6")
    A=diff(pc,idx,aa,bb).reshape(288,-1)
    t=np.load(DATA/"cal_scores.npy")[0]*json.loads((RES/"scale_lock.json").read_text())["chosen"][0]["scale"]
    ys=labels(0,idx,t,aa,bb)
    checks=[]
    for d in [8,64,192,264]:
        u=geometry(A[:,:d])[0]
        for pn in PROT:
            finite=finite_mle(u,ys[pn],aa,bb)
            ref=separation(u,ys[pn])=="finite"
            assert finite==ref,(d,pn,finite,ref)
            checks.append(dict(d=d,protocol=pn,finite=finite))
    dump(RES/"separation_check.json",checks,True)

def run(phase):
    cal=phase=="cal"
    if cal:
        if not (RES/"separation_check.json").exists():
            sep_check()
    else:
        lock=RES/"selection_lock.json"
        if not (DATA/"all_scores.npy").exists():
            prep(False)
    jobs=[(cal,b,s,f,a) for b in range(4 if cal else 8) for s in range(3)
          for f in (["2C6"] if cal else FAMILIES) for a in (["PCA","Raw"] if cal else ["PCA","Raw","RP"])]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WS_WORKERS","10"))) as pool:
        futures={pool.submit(worker,j):j for j in jobs}
        for i,fut in enumerate(as_completed(futures),1):
            try:
                fut.result()
            except Exception:
                print("FAIL",futures[fut],flush=True)
                for other in futures: other.cancel()
                raise
            if i%4==0: print(utc(),phase,i,len(jobs),flush=True)
    if cal:
        select()

if __name__=="__main__":
    run(sys.argv[1])
