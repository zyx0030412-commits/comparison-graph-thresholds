"""Leave-conversation-out ridge selection and honest pairwise evaluation."""
import sys
from collections import defaultdict
from time import monotonic
from shared import *
from common import key, now
from heads import context, edges, matrix, geometry, fit, ce, accuracy, curves, peak
from solver import separation

def recover_conversations(train):
    need={e["e"] for evs in train.values() for e in evs}
    mapping={}
    # Only turn numbers and conversation identifiers are used here.
    with open("data/conversations.jsonl",encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            cid=row["conversation_id"]
            for t in {m["turn"] for m in row["conversation_history"]}:
                event=key(cid,t)
                if event in need:
                    assert event not in mapping
                    mapping[event]=cid
    assert set(mapping)==need
    return mapping

def split_folds(u,events):
    ids=np.array([conv[e["e"]] for e in events])
    groups=sorted(set(ids),key=lambda c:key(49001,u,c))
    k=min(5,len(groups))
    if k<2: return []
    folds=[]
    for i in range(k):
        valid=groups[i::k]
        tr=[e for e,c in zip(events,ids) if c not in valid]
        va=[e for e,c in zip(events,ids) if c in valid]
        assert tr and va and {conv[e["e"]] for e in tr}.isdisjoint(conv[e["e"]] for e in va)
        folds.append((tr,va))
    assert sum(len(test) for _,test in folds)==len(events)
    return folds

def recession_index(A,y):
    lo,hi=-1,len(GRID)
    while hi-lo>1:
        mid=(hi+lo)//2
        geo=geometry(A[:,:GRID[mid]])
        if separation(geo[0],y)=="finite": lo=mid
        else: hi=mid
    return hi

def evaluate(train,test,condition,candidates,finite=False):
    # Axes: width, mode, candidate, statistic. Candidate -1 is literal zero.
    rr,y=edges(train,condition,temp); er,ey=edges(test,"H",temp)
    dims=(len(GRID),len(MODES),len(LAM)+1,2)
    result=np.zeros(dims)
    pop_scores=np.zeros(2)
    onset=[]
    for seed,z in enumerate(Z):
        A=matrix(z,rr); E=matrix(z,er)
        off=A[:,:32]@pop[condition][seed]; ev_off=E[:,:32]@pop[condition][seed]
        pop_scores+=np.array([ce(ev_off,ey).mean(),accuracy(ev_off,ey).mean()])/2
        cut=recession_index(A,y) if finite and condition=="H" else len(GRID)
        onset.append(None if cut==len(GRID) else int(GRID[cut]))
        for j,d in enumerate(GRID):
            ad=A[:,:d]; ed=E[:,:d]; G=geometry(ad)
            for k in range(2):
                which=range(len(LAM)) if candidates is None else candidates[j][k]
                for l in which:
                    if l==-1 and j>=cut:
                        result[j,k,l]=np.nan
                        continue
                    w,_=fit(ad,y,off if k else 0.,0. if l==-1 else LAM[l],G)
                    logits=ed@w+(ev_off if k else 0.)
                    result[j,k,l,0]+=ce(logits,ey).mean()/2
                    result[j,k,l,1]+=accuracy(logits,ey).mean()/2
    return result,pop_scores,len(ey),onset

def best(loss):
    # Reverse the parameter axis so exact ties choose the stronger ridge.
    return len(LAM)-1-np.argmin(loss[...,::-1],axis=-1)

def development(u):
    data=[]
    for condition in CONDITIONS:
        res,_,_,_=evaluate(train[u],test[u],condition,None)
        data.append(res[:,:,:len(LAM),0])
    return np.array(data)

def individual(u):
    rec=[]; onset_rec=[]
    folds=split_folds(u,train[u])
    for a,condition in enumerate(CONDITIONS):
        global_idx=global_choice[a]
        if folds:
            cv=np.zeros((len(GRID),2,len(LAM)))
            n=0
            for tr,va in folds:
                loss,_,size,_=evaluate(tr,va,condition,None)
                cv+=loss[:,:,:len(LAM),0]*size
                n+=size
            assert n==len(edges(train[u],"H",temp)[1])
            cv_idx=best(cv/n)
        else:
            cv_idx=np.tile(global_idx,(len(GRID),1))
        candidates=[[set([-1,int(global_idx[k]),int(cv_idx[j,k])]+([0] if condition=="H" else []))
                     for k in range(2)] for j in range(len(GRID))]
        vals,baseline,size,onsets=evaluate(train[u],test[u],condition,candidates,finite=True)
        onset_rec.append(dict(u=u,condition=condition,folds=len(folds),n_test=size,
                              onset_81011=onsets[0],onset_81012=onsets[1]))
        for j,d in enumerate(GRID):
            for k,mode in enumerate(MODES):
                methods={"global":int(global_idx[k]),"cv":int(cv_idx[j,k]),"zero":-1}
                if condition=="H":methods["weak"]=0
                for method,l in methods.items():
                    nll,acc=vals[j,k,l]
                    rec.append(dict(u=u,condition=condition,mode=mode,d=d,method=method,lam=0 if l==-1 else LAM[l],
                                    n_test=size,folds=len(folds),nll=nll,acc=acc))
                for name,(nll,acc) in [("constant",[np.log(2.),.5]),("population",baseline)]:
                    rec.append(dict(u=u,condition=condition,mode=mode,d=d,method=name,lam="",n_test=size,folds=len(folds),nll=nll,acc=acc))
    return rec,onset_rec

if __name__=="__main__":
    import os
    os.chdir(ROOT.parent/"prism")
    train,participants,Z,lp,temp,pop=context("05")
    part=sys.argv[1]
    test=obj(Path("data/dev_test.json") if part=="dev" else Path("data/heldout_test.json"))
    if part=="dev":
        assert len(test)==32
        conv=recover_conversations(train)
        put(Path("data/train_conversations.json"),conv)
        # Exercise the full pipeline on dev only and match every baseline width.
        global_choice=np.array([[3,3],[3,3]])
        u=sorted(test)[0]; rows,ons=individual(u)
        for condition in CONDITIONS:
            old_nll,old_acc,_=curves(train[u],test[u],condition,Z,temp,pop)
            for k,mode in enumerate(MODES):
                selected=[r for r in rows if r["condition"]==condition and r["mode"]==mode and r["method"]==("weak" if condition=="H" else "zero")]
                assert np.max(abs(old_nll[k]-[r["nll"] for r in selected]))<1e-8
                assert np.max(abs(old_acc[k]-[r["acc"] for r in selected]))<1e-12
        print("CV, recession and weak/zero replication check passed",u,flush=True)
        dev_scores=np.array(parallel(development,sorted(test))).mean(axis=(0,2))
        choice=best(dev_scores)
        put(OUT/"dev_lock.json",dict(utc=now(),conditions=CONDITIONS,modes=MODES,candidates=LAM.tolist(),
                                      dev_mean=dev_scores.tolist(),indices=choice.tolist(),lambda_selected=LAM[choice].tolist()))
    else:
        assert len(test)==128
        conv=obj(Path("data/train_conversations.json"))
        global_choice=np.array(obj(OUT/"dev_lock.json")["indices"])
        records=[]; onsets=[]
        for r,o in parallel(individual,sorted(test)):
            records.extend(r)
            onsets.extend(o)
        write_rows(OUT/"learning_users.csv.gz",records)
        write_rows(OUT/"recession_cv.csv",onsets)

