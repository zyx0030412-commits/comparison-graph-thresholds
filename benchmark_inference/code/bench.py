"""Archived benchmark, calibration parity check and individual fitted ridge boundaries."""
from pathlib import Path
import os,sys,csv,json,hashlib
import numpy as np
import pandas as pd
from scipy.special import xlogy
from itertools import product
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT.parent
benchmark=BASE/'frozen_benchmark'
ridge_validation=ROOT.parent/'ridge_validation'
RES=ROOT/'results'
sys.path.insert(0,str(benchmark/'code'))
os.chdir(benchmark)
from design import GRID, NEW, addresses, PROTOCOLS
from conditions import array,training
from outcome import labels
from forecast import curve_interp,record,ref_info
from fit import fit,geometry
G=np.array(GRID); Q={'4C3':192,'C12':264,'C3C9':240}
def top(z,tol=1e-8):
    return int(G[np.flatnonzero(np.isclose(z,z.max(),rtol=tol,atol=1e-10 if tol else 0))[0]])
def dest(name,rows): pd.DataFrame(rows).to_csv(RES/(name+'.csv'),index=False)
def cal():
    out=[]
    for name,idx,s,f in addresses('cal'):
        with np.load(f'data/cal_fits/{name}_{s}_{f}_raw.npz') as b,np.load(f'data/forecast/{name}_{s}_{f}.npz') as h:
            counts=h['counts'][3]; z=h['factors'][3,0,:,2]
            out.append((name,counts,b['same_new'][3,0].mean(-1),z))
    return out
def noise(calib):
    groups={}
    for name,counts,risk,_ in calib:
        l,j,r=[np.argmin(abs(G-k*counts[0])) for k in [.7,1,1.4]]
        groups.setdefault(name,[]).append(min(risk[j]-risk[l],risk[j]-risk[r]))
    z=np.array([np.median(v) for v in groups.values()])
    return 1.96*1.4826*np.median(abs(z-np.median(z)))/np.sqrt(len(z))
def transfer(calib,scales,center):
    return np.median([curve_interp(row[2],G/a,G/center) for a,row in zip(scales,calib)],axis=0)
def testarrays(s,idx,phase='eval'):
    Z=array(f'raw_{s}_{phase}.npy'); t=array(f'{phase}_teacher.npy')
    a,b=NEW.T; raw=t[idx[:,None],a]-t[idx[:,None],b]
    from scipy.special import expit
    p=expit(raw)
    return Z[idx[:,None],a]-Z[idx[:,None],b],p
def entropy(p):
    return (-xlogy(p,p)-xlogy(1-p,1-p)).mean()
def risk(X,p,w):
    z=X[:,:,:len(w)]@w
    return np.mean(np.logaddexp(0,z)-p*z)
def dev():
    name,idx,s,f=next(addresses('cal'))
    a,aa,bb=training('raw',s,idx,f); y=labels(s,idx,array('cal_teacher.npy'),aa,bb)['smooth']
    xx,p=testarrays(s,idx,'cal')
    d=160; gg=geometry(a[:,:d]); w,_,grad,_=fit(gg,y,1e-4,tol=1e-10)
    with np.load(f'data/cal_fits/{name}_{s}_{f}_raw.npz') as blob:
        diff=abs(risk(xx,p,w)-blob['same_new'][3,1,GRID.index(d)].mean())
    assert diff<1e-7 and grad<1e-7
    with np.load(f'data/forecast/{name}_{s}_{f}.npz') as b:
        X=array(f'raw_{s}_train.npy')[idx]; lp=array('reference_train.npy')[idx]
        root=ref_info(X,lp)[:,:d]; _,sv,v=gg
        err=abs(4*len(a)*np.sum((root@v.T/sv)**2)/b['factors'][3,0,GRID.index(d),2]-1)
    assert err<1e-8 and 0<entropy(p)<np.log(2)
    ca=cal(); assert np.allclose(transfer(ca,[c[1][0] for c in ca],160),transfer(ca,[c[1][1] for c in ca],192))
    assert np.all(np.diff([np.linalg.norm(a[:,:j].T@(y-.5)) for j in G])>=-1e-9)
    print('calibration PASS',diff,err,flush=True)
def run():
    ca=cal(); nz=noise(ca)
    scales={'rank':[c[1][0] for c in ca],'Fisher':[top(c[3]) for c in ca],
            'pairs':[c[1][1] for c in ca],'nodes':[c[1][2] for c in ca]}
    dest('b_calibration',[dict(block=c[0],q=c[1][0],pairs=c[1][1],fisher=top(c[3]),strict=top(c[3],0)) for c in ca])
    data=Path('results/predictions.json').read_bytes()
    records={(r['family'],r['block'],r['seed'],r['rule']):r for r in json.loads(data)['records']
             if r['ridge']==0 and r['protocol']=='smooth'}
    sep=pd.read_csv('results/observed_separation.csv').query("protocol=='hard'").set_index(['family','block','seed'])
    lock=json.loads((ROOT.parent/'tuned_ridge/results/e1_lock.json').read_text())
    print('locked lambda',[(k,lock[k]['global']) for k in ('smooth','hard','raw8')],flush=True)
    L=np.r_[0.,10.**np.arange(-6,2)]; risks=[];bs=[];cs=[];es=[];fs=[]
    draws=np.random.default_rng(224240).integers(24,size=(2000,24))
    def qualify(z,j,l,r):
        if not (l>=0 and r<len(G)):return False
        delta=z[j]-z[[l,r]]
        return bool(min(delta.mean(-1))>=.02 and np.min(np.quantile(delta[:,draws].mean(-1),.025,axis=1))>0)
    for f,b,s in product(Q,range(8),range(3)):
        q=Q[f]; j=GRID.index(q); name=f'b24_{b}'; idx=np.arange(96+b*24,120+b*24)
        ident=dict(family=f,block=b,seed=s,q=q)
        with np.load(f'data/forecast/{name}_{s}_{f}.npz') as v:
            counts=v['counts'][3]; F=v['factors'][3,0,:,2]
        with np.load(f'data/heldout_fits/{name}_{s}_{f}_raw.npz') as v:
            same=v['same_new']; lp=v['separation'][2]
        risks.append(same[3,0]); obs=same[3,0].mean(-1); sign=np.sign(obs[GRID.index(240)]-obs[GRID.index(224)])
        for method,h in [('rank',q),('Fisher',top(F)),('pairs',counts[1]),('nodes',counts[2]),('Fisher-affine',top(F))]:
            if method=='Fisher-affine':
                rec=records[f,name,s,'han_reference_fisher']; curve=np.array(rec['curve'])
            else:
                curve=transfer(ca,scales[method],h)
                ctr=h if method not in ('pairs','nodes') else h*np.median(scales['rank']/np.array(scales[method]))
                rec=record(curve,ctr,nz)
                if method in ('rank','nodes','pairs'):
                    old=records[f,name,s,method]
                    assert np.max(abs(curve-old['curve']))<1e-9 and rec['peak']==old['peak'] and rec['sign']==old['sign']
            bs.append(dict(**ident,method=method,first_fisher=top(F),strict_fisher=top(F,0),loose_fisher=top(F,1e-6),
                           plateau_rel=np.ptp(F[G>=q])/F.max(),n_at_max=np.isclose(F,F.max(),rtol=1e-8,atol=1e-10).sum(),
                           predicted=G[curve.argmax()],observed=G[obs.argmax()],peak=rec['peak'],slope_hit=int(rec['sign']==sign),
                           error=abs(G[curve.argmax()]/G[obs.argmax()]-1),fisher_q=F[j],fisher_528=F[-1],noise=nz))
        hard=same[2,1]; li,ri=[np.argmin(abs(G-q*v)) for v in (.7,1.4)]
        oldj=li+1+int(np.argmax(hard[li+1:ri].mean(-1))); freej=int(hard.mean(-1).argmax())
        miss=~np.isfinite(same[2,0]).all(-1); assert np.array_equal(miss,lp!=0) and (np.diff(miss.astype(int))>=0).all()
        jj=np.flatnonzero(miss)[0]; assert G[jj]==sep.loc[(f,b,s),'first_recession']
        cs.append(dict(**ident,first_undefined=G[jj],last_finite=G[jj-1],lp_mode=int(lp[jj]),
                       original_candidate=G[oldj],original_peak=qualify(hard,oldj,li,ri),
                       free_candidate=G[freej],free_peak=qualify(hard,freej,freej-2,freej+2)))
        A,aa,bb=training('raw',s,idx,f); ys=labels(s,idx,array('eval_teacher.npy'),aa,bb)
        tests=dict(same_new=testarrays(s,idx),new_prompt=testarrays(s,np.arange(288,384)))
        gg=geometry(A[:,:q])
        with np.load(ridge_validation/f'data/risk/{f}_{b}_{s}.npz') as cv,np.load(ROOT.parent/f'tuned_ridge/data/heldout_{name}_{s}_{f}.npz') as tuned:
            for i,condition in enumerate(('smooth','hard')):
                y=ys[condition]; M=np.linalg.norm(A.T@(y-.5))/len(A)
                for tau in (.02,.05):
                    lam=M/(2*np.sqrt(tau)); w,_,grad,_=fit(gg,y,lam,tol=1e-10)
                    assert grad<1e-7 and np.linalg.norm(w)<=M/lam+1e-8
                    for split,(X,p) in tests.items():
                        rr=risk(X,p,w)
                        for ci,method in [(0,'edge-width'),(2,'prompt-width'),(4,'edge-global'),(6,'prompt-global'),(7,'cal-global')]:
                            loss=cv[split][i,ci,j].mean()
                            es.append(dict(**ident,protocol=condition,tau=tau,M=M,bound=lam,split=split,method=method,
                                           selected=L[cv['selected'][i,ci,j]],loss_bound=rr,loss_tuned=loss,delta=rr-loss))
            for split,(X,p) in tests.items():
                for i,condition in enumerate(('smooth','raw8','hard')):
                    fs.append(dict(**ident,split=split,protocol=condition,ridge=lock[condition]['global'],loss=tuned[split][i,1,j].mean(),entropy=entropy(p)))
    (ROOT/'tmp').mkdir(exist_ok=True)
    np.savez_compressed(ROOT/'tmp'/'a_risks.npz',risk=np.array(risks).reshape(3,8,3,20,24),grid=G,families=list(Q))
    for name,rs in [('b_instances',bs),('c_instances',cs),('e_instances',es),('f_main',fs)]: dest(name,rs)
if __name__=='__main__':
    dev()
    if '--run' in sys.argv: run()

