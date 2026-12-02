"""Deterministic graph preparation, separate pre-label and evaluation stores."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
from scipy.special import softmax
from gaussian import GRID,FAMILIES

D = Path("data/design")
VIEWS = ("raw","white","raw_signal","white_signal")
SEEDS = range(3)
NEW = np.array(list(combinations(range(12,16),2)))
ALL = np.array(list(combinations(range(12),2)))
CAL_ALL = np.array(list(combinations(range(16),2)))
SPLITS=("same_new","new_prompt","old_within","old_cross")
PROTOCOLS=("oracle","raw8","hard","smooth","flip2","raw8_budget")
RIDGES=(0.,1e-4,1e-2)

def edges(family):
    a,b=[],[]
    start=0
    for k in FAMILIES[family]:
        a.extend(range(start,start+k))
        b.extend(start+(i+1)%k for i in range(k))
        start+=k
    return np.array(a),np.array(b)


def blocks(phase):
    if phase=="cal":
        for size in (16,32):
            for j in range(96//size):
                yield f"c{size}_{j}",np.arange(j*size,(j+1)*size)
    else:
        for j in range(8):
            yield f"b24_{j}",np.arange(96+j*24,96+(j+1)*24)


def addresses(phase):
    for name,idx in blocks(phase):
        for seed in SEEDS:
            for family in (("2C6",) if phase=="cal" else FAMILIES):
                yield name,idx,seed,family


def qr_basis(rng,T,t,realizable):
    base = rng.normal(size=(len(t),max(GRID)))
    if realizable:
        base[:,0]=np.linalg.solve(T,t)
    q,r=np.linalg.qr(base,mode="reduced")
    return T@(q*np.sign(np.diag(r)))


def match(t,lengths,seed,heldout):
    rng=np.random.default_rng(seed)
    best=None
    families=list(FAMILIES) if heldout else ["2C6"]
    for i in range(32 if heldout else 1):
        order=rng.permutation(12)
        metrics=[]
        for f in families:
            a,b=edges(f)
            ta,tb=t[order[a]],t[order[b]]
            margins=np.abs(ta-tb)
            metrics.append(np.r_[np.histogram(margins,bins=[0,.5,1,2,np.inf])[0]/12,
                                 np.mean(np.abs(lengths[order[a]]-lengths[order[b]]))/128,
                                 np.maximum(ta,tb).mean()])
        loss=np.ptp(metrics,axis=0).sum()
        if best is None or loss<best[0]:
            best=(loss,order,metrics)
    return best


def main():
    D.mkdir(exist_ok=True,parents=True)
    files=sorted(Path("data/rollouts").glob("*.json"))
    assert len(files)==384
    items=[json.loads(f.read_text()) for f in files]
    assert len({x["hash"] for x in items})==384
    assert all(len(x["completions"])==16 for x in items)
    X=np.stack([np.load(f.with_suffix(".npy")) for f in files]).astype(float)
    lp=np.array([x["reference"] for x in items])
    length=np.array([[len(c) for c in x["completions"]] for x in items])
    assert X.shape==(384,16,896) and np.isfinite(X).all() and np.isfinite(lp).all()
    cal=X[:96].reshape(-1,896)
    center=cal.mean(0)
    delta=cal-center
    scale=np.sqrt(np.mean(delta**2))
    X=(X-center)/scale
    cov=X[:96].reshape(-1,896).T@X[:96].reshape(-1,896)/(96*16)
    eig,V=np.linalg.eigh(cov)
    W=(V/np.sqrt(np.maximum(eig,1e-4*eig[-1])))@V.T
    t=np.zeros(896)
    t[:32]=np.random.default_rng(20261122).choice([-1.,1.],32)/np.sqrt(32)
    teacher=X@t
    sd=np.std(teacher[:96,CAL_ALL[:,0]]-teacher[:96,CAL_ALL[:,1]])
    teacher/=sd
    np.save(D/"eval_teacher.npy",teacher)
    np.save(D/"cal_teacher.npy",teacher[:96])
    np.save(D/"reference.npy",lp)
    np.save(D/"reference_train.npy",lp[:288,:12])
    np.savez(D/"transform.npz",scale=scale,center=center,eigenvalues=eig,teacher=t/sd)
    order=np.empty((3,288,12),dtype=int)
    mismatches=[]
    for seed in SEEDS:
        for i in range(288):
            loss,perm,stats=match(teacher[i],length[i],[3721,seed,i],i>=96)
            order[seed,i]=perm
            mismatches.append(dict(seed=seed,index=i,gap=float(loss),metrics=np.array(stats).tolist()))
        for view in VIEWS:
            T=W if view.startswith("white") else np.eye(896)
            proj=qr_basis(np.random.default_rng(67100+seed),T,t,view.endswith("_signal"))
            Z=X@proj
            np.save(D/f"{view}_{seed}_train.npy",Z[:288,:12])
            np.save(D/f"{view}_{seed}_cal.npy",Z[:96])
            np.save(D/f"{view}_{seed}_eval.npy",Z[:,:, :])
    np.save(D/"order.npy",order)
    (D/"matching_private.json").write_text(json.dumps(mismatches))
    print("Design ready",flush=True)
if __name__=="__main__":
    main()

