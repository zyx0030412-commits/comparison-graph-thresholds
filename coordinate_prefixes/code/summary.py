"""Paired benchmark bootstrap for minima and fixed widths; identical draws for all designs."""
import csv
from common import *
from collections import defaultdict

def write(name, rows):
    with (RES/name).open("w",newline="") as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)

def stats(a):
    lo,hi=np.quantile(a,[.025,.975])
    return float(lo),float(hi)

blocks, prompts=samples(96,True)
NBOOT=len(blocks)
weights=np.stack([np.bincount(i,minlength=96)/96 for i in prompts[:,0]])
weights=np.ascontiguousarray(weights.T)

def boot(risk):
    # r: 8 blocks x 3 seeds x widths x 96 prompts.
    vals=(risk@weights).transpose(3,0,1,2)
    out=np.empty((NBOOT,risk.shape[2]))
    for start in range(0,NBOOT,128):
        h=np.arange(start,min(start+128,NBOOT))
        draws=vals[h[:,None],blocks[h]]
        out[h]=np.median(draws.reshape(len(h),24,-1),axis=1)
    point=np.median(risk.mean(-1),axis=(0,1))
    return point,out

def peak(risk, grid, q):
    grid=np.array(grid)
    lo,hi=[int(np.argmin(abs(grid-t*q))) for t in [.7,1.4]]
    point=np.median(risk.mean(-1),axis=(0,1))
    out=dict(left=grid[lo],right=grid[hi],candidate=None,height=None,
             left_diff=None,left_lo=None,left_hi=None,right_diff=None,right_lo=None,right_hi=None,qualifies=False,at_q=False,near_q=False)
    if not np.isfinite(risk[:,:,lo:hi+1]).all():
        return out
    j=lo+1+int(point[lo+1:hi].argmax())
    out.update(candidate=grid[j],height=point[j])
    delta,bt=boot(risk[:,:,[j,j]]-risk[:,:,[lo,hi]])
    bounds=np.quantile(bt,[.025,.975],axis=0)
    good=bool(np.all(delta>=.02) and np.all(bounds[0]>0))
    out.update(left_diff=delta[0],left_lo=bounds[0,0],left_hi=bounds[1,0],
               right_diff=delta[1],right_lo=bounds[0,1],right_hi=bounds[1,1],
               qualifies=good,at_q=good and grid[j]==q,near_q=good and abs(j-list(grid).index(q))<=1)
    return out

def load_condition(condition):
    return {f:np.stack([np.stack([read_risk(b,s,f,condition) for s in range(3)]) for b in range(8)]) for f in FAMILIES}

def read_risk(b,s,f,condition):
    with np.load(DATA/f"heldout_{b}_{s}_{f}_{condition}.npz") as z:
        assert np.array_equal(z["ranks"],np.minimum(GRID,Q[f]))
        return z["risk"]

def archive(f):
    vals=[]
    from design import PROTOCOLS,RIDGES
    for b in range(8):
        group=[]
        for s in range(3):
            with np.load(B/f"data/heldout_fits/b24_{b}_{s}_{f}_raw.npz") as z:
                group.append(z["new_prompt"][PROTOCOLS.index("smooth"),RIDGES.index(0.)])
        vals.append(group)
    return np.array(vals)

def main():
    peaks,curves,comp,minima,fixed,oracle,deploy=[],[],[],[],[],[],[]
    choices=json.loads((RES/"selection_lock.json").read_text())["choices"]
    methods=["Zero","Ridge-global","Ridge-width","GD-global","GD-width"]
    for condition in ["PCA","Raw"]:
        data=load_condition(condition)
        for ki,pi,mi in np.ndindex(2,3,5):
            if mi==0 and pi:
                continue
            base=dict(condition=condition,k=KS[ki],protocol=PROT[pi],method=methods[mi])
            pts,boots={},{}
            cal_width=choices[f"{condition}-{KS[ki]}-{PROT[pi]}"]["ridge_cal_width"]
            for f in FAMILIES:
                r=data[f][:,:,ki,pi,mi]
                pt,bt=boot(r)
                pts[f],boots[f]=pt,bt
                if not pi or mi in [3,4]:
                    peaks.append(dict(**base,family=f,q=Q[f],**peak(r,GRID,Q[f])))
                qs=np.quantile(bt,[.025,.975],axis=0)
                for j,d in enumerate(GRID):
                    curves.append(dict(**base,family=f,d=d,median=pt[j],lo=qs[0,j],hi=qs[1,j],
                                       n_finite=np.isfinite(r[:,:,j]).all(-1).sum()))
            if mi==0:
                continue
            for f1,f2 in [("C12","4C3"),("2C6","C3C9")]:
                ok=np.isfinite(pts[f1])&np.isfinite(pts[f2])
                for f in [f1,f2]:
                    r=data[f][:,:,ki,pi,mi]
                    ok &= np.isfinite(r).all(axis=(0,1,3))
                if not ok.any(): raise RuntimeError("no complete comparison widths")
                ds=np.asarray(GRID)[ok]
                cells={}
                for f in [f1,f2]:
                    point=pts[f][ok]
                    best=int(point.argmin())
                    cells[f]=boots[f][:,ok].min(1)
                    lo,hi=stats(cells[f])
                    minima.append(dict(**base,family=f,d=ds[best],loss=point[best],lo=lo,hi=hi,complete_widths=len(ds)))
                delta=pts[f1][ok].min()-pts[f2][ok].min()
                lo,hi=stats(cells[f1]-cells[f2])
                comp.append(dict(**base,first=f1,second=f2,delta=delta,lo=lo,hi=hi,complete_widths=len(ds)))
                if mi==1:
                    j=GRID.index(cal_width)
                    lo,hi=stats(boots[f1][:,j]-boots[f2][:,j])
                    deploy.append(dict(**base,first=f1,second=f2,d=cal_width,loss1=pts[f1][j],loss2=pts[f2][j],
                                       delta=pts[f1][j]-pts[f2][j],lo=lo,hi=hi))
                if f1=="C12" and mi==1 and pi==0:
                    for d in [192,228,264]:
                        j=GRID.index(d)
                        lo,hi=stats(boots[f1][:,j]-boots[f2][:,j])
                        fixed.append(dict(**base,d=d,C12=pts[f1][j],four_C3=pts[f2][j],delta=pts[f1][j]-pts[f2][j],lo=lo,hi=hi))
        del data
    rp=load_condition("RP")
    for f in FAMILIES:
        for ki in range(2):
            peaks.append(dict(condition="RP-matched",k=KS[ki],protocol="smooth",method="Zero",family=f,q=Q[f],**peak(rp[f][:,:,ki,0,0],GRID,Q[f])))
        peaks.append(dict(condition="RP-archive",k="archive",protocol="smooth",method="Zero",family=f,q=Q[f],**peak(archive(f),benchmark_GRID,Q[f])))
        oscores,bscores=[],[]
        for b in range(8):
            oo,bb=[],[]
            for s in range(3):
                with np.load(DATA/f"heldout_{b}_{s}_{f}_PCA.npz") as z:
                    oo.append(z["oracle"])
                    bb.append(z["bayes"])
            oscores.append(oo)
            bscores.append(bb)
        oo,bb=np.array(oscores),np.array(bscores)
        pt,bt=boot(oo)
        for ki,k in enumerate(KS):
            lo,hi=stats(bt[:,ki])
            oracle.append(dict(family=f,k=k,oracle=pt[ki],lo=lo,hi=hi,bayes=bb[0,0,ki].mean(),
                               max_prompt_gap=abs(oo[:,:,ki]-bb[:,:,ki]).max()))
    for name,rows in [("peaks",peaks),("curves",curves),("comparisons",comp),("best",minima),("fixed_width",fixed),
                      ("oracle",oracle),("deployment",deploy)]:
        write(name+".csv",rows)
    sc=json.loads((RES/"scale_lock.json").read_text())["chosen"]
    check=[r["oracle"]<=.55 and max(v["oracle"] for v in oracle if v["k"]==r["k"])<=.55 for r in sc]
    flags=[]
    for k in KS:
        rows=[r for r in comp if r["first"]=="C12" and r["protocol"]=="smooth" and r["method"]=="Ridge-global" and r["k"]==k]
        flags.append(next(r["hi"] for r in rows if r["condition"]=="PCA")<0 and next(r["delta"] for r in rows if r["condition"]=="Raw")<0)
    verdict="supported" if any(g and f for g,f in zip(check,flags)) else "unsupported" if any(check) else "INCONCLUSIVE"
    dump(RES/"decision.json",dict(utc=utc(),k=KS,check=list(map(bool,check)),sign_and_ci=list(map(bool,flags)),verdict=verdict))
if __name__=="__main__":
    main()
