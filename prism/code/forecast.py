"""Development outcomes, pre-evaluation forecasts."""
import sys
from heads import *
from graphs import components,face_pmf

def check(tag,ctx):
    train,participants,Z,lp,temp,pop=ctx
    dev=obj(D/"dev_test.json")
    heldout={u["u"] for u in participants if u["group"]=="heldout"}
    assert not heldout.intersection(dev) and len(dev)==32 and len(heldout)==128
    checked=[]
    for u in list(dev)[:4]:
        for p in ("H","S"):
            rs,y=edges(train[u],p,temp)
            B,_,q=components(rs)
            assert np.linalg.matrix_rank(B)==q
            A=matrix(Z[0],rs)[:,:8];w,g=fit(A,y,0.,ridge(p,y))
            wt,gt=fit(A,y,0.,ridge(p,y),tol=1e-11)
            assert np.max(abs(ce(A@w,y)-ce(-A@w,1-y)))<1e-10
            obj1=ce(A@w,y).mean()+ridge(p,y)*(w@w)/2
            obj2=ce(A@wt,y).mean()+ridge(p,y)*(wt@wt)/2
            assert abs(obj1-obj2)<1e-7
            checked.append([g,gt,float(abs(obj1-obj2))])
    assert np.allclose(face_pmf(2,((0,1),)),[.5,.5])
    assert graph([(0,1),(1,2),(2,0)],True)[-1] is None
    assert graph([(0,1)],True)[-1]==1
    put(R/f"check_{tag}.json",dict(utc=now(),passed=True,max_grad=np.max(checked,axis=0).tolist(),temp=temp))
def forecast(events,proto,Z,lp,temp):
    rs,y=edges(events,proto,temp)
    if len(rs)<(2 if proto=="A" else 1):return None
    arcs=oriented(rs,y) if proto=="H" else rs
    q,_,labs,h=graph(arcs,proto=="H")
    scores=np.zeros(len(GRID))
    for z in Z:
        root=ref_root(z,lp,events);A=matrix(z,rs)
        for j,d in enumerate(GRID):
            scores[j]+=fisher(geometry(A[:,:d]),root,d,len(rs))/2
    j=int(np.argmax(scores))
    return dict(q=q,m=len(rs),n=len(labs),cone=h,proposed=near(h) if h is not None else (None if proto=="H" else near(q)),pair=len(rs),node=len(labs),han=int(GRID[j]) if 0<j<len(GRID)-1 else None)
def transform(x,c):
    return near(x*c) if x is not None else None
def calibrate(records,obs):
    rules={}
    for p in PROTOCOLS:
        for k,mode in enumerate(MODES):
            for b in ("pair","node","han"):
                cl=[]
                for c in np.arange(10,81)/40:
                    err=[error(transform(rec[b],c),obs[u,p][k]) for (u,p_),rec in records.items() if p_==p and (u,p) in obs]
                    cl.append((float(np.median(err)) if err else 1,abs(c-1),c))
                rules["/".join((p,mode,b))]=float(min(cl)[2])
    return rules
def main(tag):
    ctx=context(tag);check(tag,ctx)
    train,participants,Z,lp,temp,pop=ctx;dev=obj(D/"dev_test.json")
    reco={};observed={};cal=[]
    for user in participants:
        u=user["u"]
        for p in PROTOCOLS:
            rec=forecast(train[u],p,Z,lp,temp)
            if rec is None:continue
            reco[u,p]=rec
            if u in dev:
                loss,_,g=curves(train[u],dev[u],p,Z,temp,pop)
                loc=[peak(v) for v in loss];observed[u,p]=loc
                cal.append(dict(u=u,protocol=p,obs=loc,**rec))
    rules=calibrate(reco,observed)
    put(R/f"calibration_{tag}.json",dict(scales=rules,development=cal))
    predictions=[]
    for (u,p),rec in reco.items():
        if u in dev:continue
        for mode in MODES:
            row=dict(u=u,protocol=p,mode=mode,**rec)
            for b in ("pair","node","han"):
                row[b+"_raw"]=transform(rec[b],1.)
                row[b+"_cal"]=transform(rec[b],rules["/".join((p,mode,b))])
            predictions.append(row)
    put(R/f"predictions_{tag}.json",predictions)
    print("forecast done",tag,now(),flush=True)
if __name__=="__main__":main(sys.argv[1])

