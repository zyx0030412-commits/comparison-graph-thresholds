"""Run from the multipref0 root. Each process handles one graph/user; original modules remain read-only."""
import argparse, csv, json, multiprocessing as mp, os, sys
from pathlib import Path
import numpy as np
from separation import coupling_test, development_check, encode_t, onset, simulate

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
LAM=(1e-6,1e-4,1e-2)
def read(path):
    return json.loads(Path(path).read_text())
def write(path,obj):
    def native(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x))
    Path(path).write_text(json.dumps(obj,default=native,allow_nan=False,separators=(",",":"))+"\n")

def streams(i):
    return [np.random.default_rng([50050,int(TAG),int(DATASET=="multi"),int(heldout),i,k]) for k in range(3)]

def fit_prism(u):
    idx=USERS.index(u)
    ev=TRAIN[u]
    rows,y=P.edges(ev,"H",1)
    er,ey=P.edges(TEST[u],"H",1)
    nodes=sorted({i for e in ev for i in e["ns"]})
    ix={n:i for i,n in enumerate(nodes)}
    ed=np.array([(ix[a],ix[b]) for a,b in rows])
    events=[np.array([ix[n] for n in e["ns"]]) for e in ev]
    signs=2*y-1
    f=X[nodes]
    q,_,_,iso=P.graph(P.oriented(rows,y),True)
    rank=int(np.linalg.matrix_rank(f[ed[:,0]]-f[ed[:,1]]))
    assert rank<=q
    cap=min(rank,96)
    hist=simulate(f,ed,signs,events,rank,streams(idx)) if heldout else []
    risks=np.zeros((3,2,len(P.GRID)))
    records=[]
    maxgrad=0.
    for seed,z in enumerate(Z):
        a=P.matrix(z,rows)
        b=P.matrix(z,er)
        signed=a*signs[:,None]
        t=onset(signed,cap)
        if not heldout:
            development_check(signed,t,cap)
            if idx<2: coupling_test(f,ed,signs,cap)
        records.append(dict(seed=seed,t=encode_t(t),right_censored=bool(not np.isfinite(t) and cap<rank)))
        for j,d in enumerate(P.GRID):
            geom=P.geometry(a[:,:d])
            for k,lam in enumerate(LAM):
                w,g=P.fit(a[:,:d],y,0.,lam,geom)
                maxgrad=max(g,maxgrad)
                risks[k,seed,j]=P.ce(b[:,:d]@w,ey).mean()
    peaks=[P.peak(c) for c in risks.mean(axis=1)]
    seedpeaks=[[P.peak(c) for c in rr] for rr in risks]
    ref=REF[u]
    assert peaks[1]==ref["peak"],(u,TAG,peaks[1],ref)
    if not heldout:
        assert P.near(iso)==ref["iso"]
    return dict(unit=u,q=q,rank=rank,m=len(ed),n=len(nodes),active=len(nodes),iso=iso,hist=hist,
                rows=records,peaks=peaks,seedpeaks=seedpeaks,curves=risks.tolist(),maxgrad=maxgrad)

def init_prism():
    global P, X,TRAIN,TEST,Z,USERS,REF
    import heads as P
    TRAIN=read("data/train.json")
    people=read("results/participants.json")
    dev=[r["u"] for r in people if r["group"]=="dev"]
    Z,_=P.bases(TAG,TRAIN,dev)
    X=np.load(ROOT.parent/("prism" if DATASET=="prism" else "multipref")/f"data/features_{TAG}.npz")["X"].astype(float)
    group="heldout" if heldout else "dev"
    USERS=sorted(r["u"] for r in people if r["group"]==group)
    TEST=read("data/"+group+"_test.json")
    assert set(TEST)==set(USERS) and len(USERS)==(128 if heldout else 32)
    if heldout:
        REF={r["u"]:r for r in read(f"results/outcomes_{TAG}.json") if (r["protocol"],r["mode"])==("H","pure")}
    else:
        REF={r["u"]:dict(peak=r["obs"][0],iso=r["proposed"]) for r in read(f"results/calibration_{TAG}.json")["development"] if r["protocol"]=="H"}
    return USERS

def fit_multi(job):
    q,b,seed=job
    ids=BLOCKS[b]
    es=M.edges_for(ids,seed,q)
    nodes=np.array([PTR[i]+k for i in ids for k in range(4)])
    pos={v:k for k,v in enumerate(nodes)}
    ed=np.array([(pos[PTR[i]+a],pos[PTR[i]+c]) for i,a,c in es])
    f=X[nodes]
    z=Z[seed]
    a=M.design(z,PTR,es)
    y=M.training_labels(TRAIN,es,seed,"hard")
    signs=y*2-1
    assert np.linalg.matrix_rank(f[ed[:,0]]-f[ed[:,1]])==q
    signed=a*signs[:,None]
    t=onset(signed,q)
    if not heldout:
        development_check(signed,t,q)
        if b==seed==0: coupling_test(f,ed,signs,q)
    elif q in M.OLD:
        old=LPREF[(M.OLD[q],b,seed)]
        assert all((d>=t)==v for d,v in old)
    hist=simulate(f,ed,signs,None,q,streams(1000*q+10*b+seed)) if heldout else []
    risk=np.empty((3,len(M.GRID),len(EVAL[seed][2])))
    maxgrad=0.
    for j,d in enumerate(M.GRID):
        geom=MF.geometry(a[:,:d])
        for k,lam in enumerate(LAM):
            w,_,g,_=MF.fit(geom,y,lam)
            maxgrad=max(maxgrad,g)
            risk[k,j]=M.score(EVAL[seed],w)
    rec=dict(unit=str(q),block=b,seed=seed,t=encode_t(t),q=q,rank=q,m=len(es),n=len(nodes),
             active=len(set(ed.ravel())),iso=ISO[q],hist=hist,maxgrad=maxgrad,right_censored=False)
    return rec,risk

def init_multi():
    global M, MF, X, PTR, TRAIN, BLOCKS, Z, EVAL, ISO, REF, LPREF
    import study as M
    import fit as MF
    f=np.load(ROOT.parent/("prism" if DATASET=="prism" else "multipref")/f"data/features_{TAG}.npz")
    X=f["X"].astype(float); PTR=f["ptr"]
    if heldout:
        tab=read(ROOT.parent/"multipref/data/heldout_labels.json")
        test=[g for g in read(ROOT.parent/"multipref/data/test_labels.json") if g["source"]=="human"]
        assert len(test)==96 and sum(len(e["v"]) for g in test for e in g["edges"])==752
        REF={r["q"]:r for s in ("original","extension") for r in read(f"results/observed_{s}.json") if r["model"]==TAG and r["protocol"]=="hard"}
        LPREF={}
        for row in csv.DictReader(open(ROOT.parent/f"multipref/results/lp_{TAG}.csv")):
            key=row["family"],int(row["block"]),int(row["seed"])
            LPREF.setdefault(key,[]).append((int(row["d"]),row["status"] in ("full","quasi")))
    else:
        dev=read(ROOT.parent/"multipref/data/development.json")
        tab=[g for g in dev if g["split"]=="caltrain"]
        test=[g for g in dev if g["split"]=="calval"]
        REF={q:read(ROOT.parent/f"multipref/results/calibration_{TAG}.json")[fam+"_hard"] for q,fam in M.OLD.items()}
    TRAIN={g["index"]:g for g in tab}
    BLOCKS=M.blocks("heldout" if heldout else "caltrain")
    qs=list(M.PLANS) if heldout else list(M.OLD)
    ISO={}
    # Reconstruct Crofton medians directly from the archived component PMFs.
    for q in qs:
        ref=read("results/cones_"+("original" if q in M.OLD else "extension")+".json")
        pmf=ref["pmfs"]
        atoms={"T":["T"],"K":["K"],"M":["edge","edge"],"P":["path4"],"C":["cycle4"]}
        joint=np.ones(1)
        for c in M.PLANS[q]:
            for name in atoms[c]: joint=np.convolve(joint,pmf[name])
        cdf=np.array([2*sum(joint[q-d+1::2]) for d in range(1,q+1)])
        r=ref["forecasts"][str(q)]
        ISO[q]=int(np.flatnonzero(cdf>=.5)[0])+1
        assert ISO[q]==r["integer"] and M.GRID[np.argmin(abs(M.GRID-ISO[q]))]==r["grid"] and np.allclose(np.clip(cdf,0,1),r["cdf"])
        if q in M.OLD:
            assert r["grid"]==read(ROOT.parent/"multipref/results/cones.json")["families"][M.OLD[q]]["peak"]
    Z=[M.projected(TAG,s)[0] for s in range(3)]
    EVAL=[M.evaluation(test,z,PTR,s,"soft") for s,z in enumerate(Z)]
    return [(q,b,s) for q in qs for b in range(len(BLOCKS)) for s in range(3)]

def run(part,dataset,tag):
    global TAG,DATASET,heldout
    TAG=tag; DATASET=dataset; heldout=part=="heldout"
    if heldout:
        assert all((OUT/f"dev_{ds}_{t}.json").is_file() for ds in ("prism","multi") for t in ("05","15"))
    study = ROOT.parent / ("prism" if dataset=="prism" else "multipref_designs")
    os.chdir(study)
    sys.path.insert(0,str(study/"code"))
    is_prism=dataset=="prism"
    jobs=init_prism() if is_prism else init_multi()
    print(part,dataset,tag,len(jobs),"jobs",flush=True)
    worker = fit_prism if is_prism else fit_multi
    if "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(8) as pool:
            out=list(pool.imap(worker,jobs))
    else:
        out=list(map(worker,jobs))
    if is_prism:
        result=dict(grid=P.GRID,records=out,checked_native_peaks=len(jobs),gradient_max=max(r["maxgrad"] for r in out))
    else:
        recs,risks=zip(*out)
        design_peaks=[]
        for q in sorted({r["q"] for r in recs}):
            matched=[risk for r,risk in zip(recs,risks) if r["q"]==q]
            cube=np.stack(matched).reshape(len(BLOCKS),3,*matched[0].shape)
            peaks=[M.peak(cube[:,:,k]) for k in range(3)]
            drift=float(np.max(abs(peaks[1]["curve"]-REF[q]["curve"])))
            assert drift<1e-6 and peaks[1]["peak"]==REF[q]["peak"],(q,drift,peaks[1]["peak"],REF[q]["peak"])
            design_peaks.append(dict(q=q,peaks=peaks,archive_curve_maxdiff=drift))
        result=dict(grid=M.GRID,records=recs,designs=design_peaks,checked_native_peaks=len(design_peaks),gradient_max=max(r["maxgrad"] for r in recs))
    write(OUT/f"{part}_{dataset}_{tag}.json",result)
    print("PASS",part,dataset,tag,"native peaks",result["checked_native_peaks"],flush=True)

if __name__=="__main__":
    part,dataset,tag=sys.argv[1:]
    run(part,dataset,tag)
