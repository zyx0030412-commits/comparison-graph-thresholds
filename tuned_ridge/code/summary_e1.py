"""Apply archived peak rules and form paired bootstrap differences of minima."""
import sys
from pathlib import Path
import csv
import json
import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0,str((WS.parent / "frozen_benchmark") / "code"))
from evaluate import G, samples, classify, replicate_peak
from design import blocks
from collections import Counter

def write(name,rows):
    with (WS/"results"/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def boots(curves,ext):
    # b,s,d,p; each sampled block position has its own (same_new) or common (external) prompt draw.
    n=curves.shape[-1]
    ids,idx=samples(n,ext)
    vals=[]
    for start in range(0,len(ids),40):
        bs=ids[start:start+40]
        ps=idx[start:start+40]
        weights=(np.eye(n)[ps].mean(axis=-2))
        m=np.einsum("absdp,abp->absd",curves[bs],weights)
        vals.append(np.median(m,axis=(1,2)))
    return np.concatenate(vals)

def clean(x):
    if x is None or not np.isfinite(x):return None
    return float(x)

def main():
    records=[]; comparisons=[]; curves=[]; individuals=[]
    for split in ["same_new","new_prompt"]:
        ext=split=="new_prompt"
        for f1,f2 in [("C12","4C3"),("2C6","C3C9")]:
            boot={}
            point={}
            for family in [f1,f2]:
                q={"C12":264,"4C3":192,"2C6":240,"C3C9":240}[family]
                j=int(np.where(G==q)[0][0])
                data=np.array([[np.load(WS/f"data/heldout_{name}_{s}_{family}.npz")[split] for s in range(3)] for name,_ in blocks("heldout")])
                for i,p in enumerate(["smooth","raw8","hard"]):
                    base=data[:,:,i,0]
                    tuned=data[:,:,i,1]
                    diff=(base[:,:,j]-tuned[:,:,j])[:,:,None,:]
                    valid=np.isfinite(diff).all(-1).sum()
                    gap=None
                    if valid==24:
                        bb=boots(diff,ext)
                        gap=[float(np.median(diff.mean(-1))),*np.quantile(bb,[.025,.975]).tolist()]
                    for k,condition in enumerate(["zero","global","width"]):
                        r=data[:,:,i,k]
                        vals=np.median(r.mean(-1),axis=(0,1))
                        ss=classify(r,q,ext)
                        counts=Counter()
                        known=0
                        for b in range(8):
                            for s in range(3):
                                ok,h=replicate_peak(r[b,s],q)
                                known+=int(ok)
                                if h is not None:counts[h]+=1
                                individuals.append(dict(split=split,family=family,protocol=p,condition=condition,block=b,seed=s,known=ok,peak=h))
                        l,rr=[np.where(G==d)[0][0] for d in ss["shoulders"]]
                        best=int(np.nanargmin(vals))
                        records.append(dict(split=split,family=family,q=q,protocol=p,condition=condition,
                            **ss,instances=sorted(counts.items()),known_instances=known,
                            shoulder=bool(ss["peak"] is None and vals[j]>max(vals[l],vals[rr])),
                            best=int(G[best]),minimum=float(vals[best]),gap=gap,finite_gap=int(valid)))
                        if k:
                            boot[family,p,condition]=boots(r,ext)
                            point[family,p,condition]=vals
                        for t,d in enumerate(G):
                            curves.append(dict(split=split,family=family,q=q,protocol=p,condition=condition,
                                d=int(d),median=clean(vals[t]),finite=int(np.isfinite(r[:,:,t,0]).sum())))
            for p in ["smooth","raw8","hard"]:
                for condition in ["global","width"]:
                    a=point[f1,p,condition];b=point[f2,p,condition]
                    ok=np.isfinite(a)&np.isfinite(b)
                    delta=min(a[ok])-min(b[ok])
                    x=boot[f1,p,condition][:,ok].min(1)-boot[f2,p,condition][:,ok].min(1)
                    comparisons.append(dict(split=split,protocol=p,condition=condition,first=f1,second=f2,
                        delta=delta,lo=np.quantile(x,.025),hi=np.quantile(x,.975)))
    (WS/"results/e1_peaks.json").write_text(json.dumps(records,indent=2,allow_nan=False))
    write("e1_min_differences.csv",comparisons)
    write("e1_curves.csv",curves)
    write("e1_instances.csv",individuals)
if __name__=="__main__":main()
