"""Realized mixed-target LP and the multipref boundary intervention."""
import csv
import os
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
source=WS.parent/"multipref"
os.chdir(source)
sys.path.insert(0,str(source/"code"))
from design import *
from inference import peak
from predict import check
from fit import separation

def clip(y,eta):
    return np.where(y==0,eta,np.where(y==1,1-eta,y))

def main():
    for tag in ["05","15"]:
        checks=check(tag)
        y=np.array([.5,1.])
        assert separation(np.eye(2),y)=="quasi" and separation(np.ones((2,1)),y)=="finite"
        assert np.array_equal(clip(y,0),y) and np.array_equal(clip(y,.1),[.5,.9])
        dev={g['index']:g for g in read(DATA/'development.json')}
        Z,ptr,_=projected(tag,0)
        es=block_edges(blocks("caltrain")[0],0,"low")
        A=design(Z,ptr,es)
        y=training_labels(dev,es,0,"soft")
        assert np.array_equal(fitted(A,clip(y,0),18)[0],fitted(A,y,18)[0])
    heldout={g["index"]:g for g in read(DATA/"heldout_labels.json")}
    human=[g for g in read(DATA/"test_labels.json") if g["source"]=="human"]
    assert len(human)==96 and len(heldout)==96
    summaries=[]
    rows=[]
    for tag in ["05","15"]:
        r=np.empty((2,2,12,3,len(GRID),len(human)))
        for s in range(3):
            Z,ptr,_=projected(tag,s)
            ev=evaluation(human,Z,ptr,s,"soft")
            for b,ids in enumerate(blocks("heldout")):
                for f,(family,q) in enumerate(zip(FAMILIES,[20,24])):
                    es=block_edges(ids,s,family)
                    A=design(Z,ptr,es)
                    y=training_labels(heldout,es,s,"soft")
                    T=next((d for d in range(1,q+1) if separation(geometry(A[:,:d])[0],y)!="finite"),None)
                    rows.append(dict(model=tag,family=family,block=b,seed=s,boundary=int(sum((y==0)|(y==1))),onset=T))
                    for h,eta in enumerate([.05,.1]):
                        for j,d in enumerate(GRID):
                            w,_,_=fitted(A,clip(y,eta),d)
                            r[f,h,b,s,j]=score(ev,w)
        with np.load(DATA/f"risks_{tag}.npz") as ref:
            for f,family in enumerate(FAMILIES):
                for h,eta in enumerate([0.,.05,.1]):
                    risks=ref["human"][f,0] if h==0 else r[f,h-1]
                    summaries.append(dict(model=tag,family=family,eta=eta,**peak(risks)))
        np.savez_compressed(WS/f"data/e2_{tag}.npz",risks=r)
    with (WS/"results/e2_onset.csv").open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    put(WS/"results/e2_peaks.json",summaries)
if __name__=="__main__":
    main()
