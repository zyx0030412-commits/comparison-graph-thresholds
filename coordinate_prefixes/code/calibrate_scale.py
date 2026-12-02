"""Fit the coordinate transforms and choose teacher scales on calibration prompts."""
import os

from common import *
from conditions import training, array
from outcome import test_pairs
from design import PROTOCOLS, RIDGES
from gd import gd_path

def archived_parity():
    os.chdir(B)
    idx=np.arange(16)
    A,aa,bb=training("raw",0,idx,"2C6")
    t=array("cal_teacher.npy")
    y=labels(0,idx,t,aa,bb)["smooth"]
    X,p=test_pairs(array("raw_0_cal.npy"),t,idx,np.arange(16,96),array("order.npy")[0,idx],"2C6",aa,bb)[1]
    with np.load(B/"data/cal_fits/c16_0_0_2C6_raw.npz") as f:
        reference=f["new_prompt"][PROTOCOLS.index("smooth"),RIDGES.index(1e-4)]
    delta=[]
    for d in [16,160,264]:
        w,_=stable_fit(geometry(A[:,:d]),y,1e-4)
        delta.append(float(abs(score(X[:,:,:d],w,p)-reference[benchmark_GRID.index(d)]).max()))
    assert max(delta)<1e-7
    return max(delta)

def main():
    prep(True)
    parity=archived_parity()
    pc=np.load(DATA/"cal_PCA.npy")
    s=np.load(DATA/"cal_scores.npy")
    scale_list=[1,1.5,2,3,4,6,8]
    rows=[]
    chosen=[]
    obj_errors=[]
    gd_errors=[]
    oracle_gaps=[]
    for ki,k in enumerate(KS):
        for sc in scale_list:
            scores=[]
            t=s[ki]*sc
            for fold in range(4):
                idx=np.arange(24*fold,24*(fold+1))
                ext=np.setdiff1d(np.arange(96),idx)
                X=eval_features(pc[:,:,:k],ext)
                p=expit(eval_features(t,ext))
                for seed in range(3):
                    aa,bb=ordered_edges(idx,seed,"2C6")
                    A=diff(pc[:,:,:k],idx,aa,bb).reshape(-1,k)
                    g=geometry(A)
                    ys=labels(seed,idx,t,aa,bb)
                    risk=np.zeros((2,len(LAM)))
                    for j,protocol in enumerate(("oracle","smooth")):
                        y=ys[protocol]
                        for li,lam in enumerate(LAM):
                            w,_=stable_fit(g,y,lam)
                            risk[j,li]=score(X,w,p).mean()
                            z=A@w
                            primal=(np.logaddexp(0,z)-y*z).mean()+lam*(w@w)/2
                            u,sv,vt=g
                            c=(vt@w)*sv
                            projected=(np.logaddexp(0,u@c)-y*(u@c)).mean()+lam*((c/sv)@(c/sv))/2
                            err=np.linalg.norm(A.T@(expit(z)-y)/len(y)+lam*w)
                            obj_errors.append(max(abs(primal-projected),err))
                        if protocol=="oracle":
                            bayes=(np.logaddexp(0,eval_features(t,ext))-p*eval_features(t,ext)).mean()
                            oracle_gaps.append(abs(risk[j,0]-bayes))
                    scores.append(risk)
                    if fold==0 and seed==0 and sc==1:
                        Y=np.column_stack([ys[pn] for pn in PROT])
                        for width in [8, min(192,pc.shape[-1])]:
                            Ad=diff(pc[:,:,:width],idx,aa,bb).reshape(-1,width)
                            sv=geometry(Ad)[1][0]
                            direct=np.zeros((width,Y.shape[1]))
                            eta=4*len(Y)/sv**2
                            path=dict(gd_path(Ad,Y,sv,[0,1,2,4,8]))
                            previous=np.full(Y.shape[1],np.inf)
                            for h in range(9):
                                z=Ad@direct
                                loss=(np.logaddexp(0,z)-Y*z).mean(0)
                                assert np.all(loss<=previous+1e-13)
                                previous=loss
                                if h in path:
                                    gd_errors.append(np.max(abs(Ad@(path[h]-direct))))
                                direct-=eta*(Ad.T@(expit(z)-Y))/len(Y)
            risk=np.mean(scores,axis=0)
            best=np.argmin(risk,axis=1)
            row=dict(k=k,scale=sc,oracle=float(risk[0,best[0]]),smooth=float(risk[1,best[1]]),
                     oracle_lambda=LAM[best[0]],smooth_lambda=LAM[best[1]])
            rows.append(row)
            if max(row["smooth"],row["oracle"])<=.55:
                break
        eligible=[v for v in rows if v["k"]==k and v["oracle"]<=.55]
        pick=min(eligible,key=lambda r:(r["smooth"]>.55,r["scale"] if r["smooth"]<=.55 else r["smooth"])) if eligible else min([v for v in rows if v["k"]==k],key=lambda r:r["oracle"])
        chosen.append(pick)
    assert max(obj_errors)<1e-7 and max(gd_errors)<1e-10 and max(oracle_gaps)<1e-8
    dump(RES/"scale_lock.json",dict(utc=utc(),chosen=chosen,search=rows),True)
    dump(RES/"check.json",dict(utc=utc(),archived_max_error=parity,primal_gradient_or_objective_max=float(max(obj_errors)),
         gd_max_logit_error=float(max(gd_errors)),visible_oracle_max_bayes_gap=float(max(oracle_gaps))),True)
    print("Scale and calibration checks complete",chosen,flush=True)
if __name__=="__main__":
    main()
