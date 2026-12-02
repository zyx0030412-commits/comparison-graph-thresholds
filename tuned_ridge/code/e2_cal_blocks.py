"""Companion LP ledger for the two development training blocks."""
import csv
from e2 import WS, read, DATA, blocks, FAMILIES, projected, block_edges, design, training_labels, geometry, separation

rows=[]
dev={g["index"]:g for g in read(DATA/"development.json")}
for model in ["05","15"]:
    for s in range(3):
        Z,ptr,_=projected(model,s)
        for b,ids in enumerate(blocks("caltrain")):
            for f,q in zip(FAMILIES,[20,24]):
                es=block_edges(ids,s,f)
                A=design(Z,ptr,es)
                y=training_labels(dev,es,s,"soft")
                onset=next((d for d in range(1,q+1) if separation(geometry(A[:,:d])[0],y)!="finite"),None)
                rows.append(dict(model=model,family=f,block=b,seed=s,boundary=int(sum((y==0)|(y==1))),onset=onset))
with (WS/"results/e2_cal_onset.csv").open("w",newline="") as handle:
    wr=csv.DictWriter(handle,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
