"""Fit personal heads and evaluate their loss curves on held-out choices."""
from collections import Counter
import csv,gzip,sys
from heads import *
def main(tag):
    train,participants,Z,lp,temp,pop=context(tag);test=obj(D/"heldout_test.json")
    records=[];maxgrad=0.;shared=[];strata=[]
    popnodes={n for u in participants if u["group"]=="dev" for e in train[u["u"]] for n in e["ns"]}
    with gzip.open(R/f"curves_{tag}.csv.gz","wt",newline="") as f:
        wr=csv.writer(f);wr.writerow(["u","protocol","mode","d","nll","accuracy"])
        for u,ev in test.items():
            own={n for e in train[u] for n in e["ns"]}
            er,ey=edges(ev,"H",temp)
            shared.append(dict(u=u,m=len(er),train_nodes=len(own),test_nodes=len({n for a in er for n in a}),within_shared=sum(a in own or b in own for a,b in er),population_shared=sum(a in popnodes or b in popnodes for a,b in er)))
            masks={key:np.array([a in ns or b in ns for a,b in er]) for key,ns in [("personal_train",own),("population_train",popnodes)]}
            tr,ty=edges(train[u],"H",temp)
            for k,mode in enumerate(MODES):
                pairloss=np.zeros(len(er));pairacc=np.zeros(len(er))
                for s,z in enumerate(Z):
                    A=matrix(z,tr)[:,:32];E=matrix(z,er)[:,:32]
                    w,_=fit(A,ty,A@pop["H"][s] if k else 0.,1e-4)
                    logits=E@w+(E@pop["H"][s] if k else 0.)
                    pairloss+=ce(logits,ey)/2;pairacc+=accuracy(logits,ey)/2
                for name,seen in masks.items():
                    for reuse,mask in [("seen",seen),("new",~seen)]:
                        if mask.any():
                            strata.append(dict(u=u,mode=mode,source=name,reuse=reuse,pairs=int(mask.sum()),nll=float(pairloss[mask].mean()),accuracy=float(pairacc[mask].mean())))
            for p in PROTOCOLS:
                data=curves(train[u],ev,p,Z,temp,pop)
                if data is None:continue
                ls,acc,g=data;maxgrad=max(g,maxgrad)
                for k,mode in enumerate(MODES):
                    for j,d in enumerate(GRID):
                        wr.writerow([u,p,mode,d,ls[k,j],acc[k,j]])
                    j=int(np.where(GRID==32)[0][0])
                    records.append(dict(u=u,protocol=p,mode=mode,peak=peak(ls[k]),nll32=float(ls[k,j]),acc32=float(acc[k,j])))
    put(R/f"outcomes_{tag}.json",records)
    put(R/f"shared_{tag}.json",strata)
    put(R/f"eval_check_{tag}.json",dict(utc=now(),max_grad=maxgrad,participants=shared))
    print("evaluated",tag,len(test),flush=True)
if __name__=="__main__":main(sys.argv[1])

