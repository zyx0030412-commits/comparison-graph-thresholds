"""multipref_designs analysis. Run from the multipref_designs root, using the frozen multipref modules."""
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "multipref/code"))
import numpy as np
from scipy.sparse.csgraph import connected_components
from common import DATA, GRID, R, digest, put, read, utc
from design import (PAIRS, PROTOCOLS, block_edges, blocks, design, evaluation,
                    fitted, graph_info, han, projected, score, training_labels)
from inference import peak
from cones import component

ORIG = Path(__file__).resolve().parents[2] / "multipref/results"
MODELS = ("05", "15")
MOTIFS = {"T": [(0,1),(1,2),(2,0)], "M": [(0,1),(2,3)],
          "C": [(0,1),(1,2),(2,3),(3,0)], "K": PAIRS, "P": [(0,1),(1,2),(2,3)]}
PLANS = {16:"TTTTTTTT", 18:"MMMKMMMK", 20:"MCMCMCMC", 22:"MCPPMCPP", 24:"PPPPPPPP"}
OLD = {20:"low", 24:"high"}
EXPECTED = {"05":{20:[18,12],24:[22,14]}, "15":{20:[18,14],24:[22,14]}}

def csvout(filename, rows):
    with (R / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def edges_for(ids, seed, q):
    result = []
    for i, motif in zip(ids, PLANS[q], strict=True):
        perm = np.random.default_rng([37210, seed, int(i)]).permutation(4)
        for a,b in MOTIFS[motif]:
            left,right = sorted((int(perm[a]), int(perm[b])))
            result.append((int(i),left,right))
    return result

def graph(ids, edges, q):
    incidence = np.zeros((24,32))
    for row,(i,a,b) in enumerate(edges):
        col = 4 * list(ids).index(i)
        incidence[row,col+a] = 1
        incidence[row,col+b] = -1
    count, labels = connected_components(abs(incidence.T @ incidence), directed=False)
    sizes = np.bincount(labels)
    deg = abs(incidence).sum(0).astype(int)
    assert len(set(edges)) == len(edges) == 24 and len(set(ids)) == 8
    assert np.linalg.matrix_rank(incidence) == 32-count == q
    assert (deg>0).sum() == (24 if q==16 else 32)
    return dict(q=q, pairs=24, nodes=32, active_nodes=int((deg>0).sum()), components=count,
                reach=sum(sizes*(sizes-1))/96, degree_hist=np.bincount(deg,minlength=4),
                motifs=PLANS[q])

CODE = Path(__file__).resolve().parent




def check():
    hashes = {}
    for name in ("development.json", "heldout_labels.json", "test_labels.json", "features_05.npz", "features_15.npz"):
        key = "data/" + name
        hashes[key] = digest(DATA/name)
    split = read(R/"splits.json")
    assert len({g["p"] for g in split})==len(split)
    nodes=[h for g in split for h in g["node_hashes"]]
    assert len(set(nodes))==len(nodes)
    dev = {g["index"]:g for g in read(DATA/"development.json")}
    ids = blocks("caltrain")[0]
    checks=[]
    for model in MODELS:
        for s in range(3):
            Z,ptr,lp=projected(model,s)
            for q in PLANS:
                edges=edges_for(ids,s,q)
                g=graph(ids,edges,q)
                if q in OLD:
                    assert edges==block_edges(ids,s,OLD[q])
                    assert graph_info(edges)["reach"]==g["reach"]
                A=design(Z,ptr,edges)
                assert np.linalg.matrix_rank(A)==q
                for protocol in PROTOCOLS:
                    y=training_labels(dev,edges,s,protocol)
                    assert np.isin(y, [0,.125,.25,.375,.5,.625,.75,.875,1] if protocol=="soft" else [0,1]).all()
                    w,grad,gap=fitted(A,y,6)
                    logits=A[:,:6]@w
                    p=1/(1+np.exp(-logits))
                    ce=-(y*np.log(p)+(1-y)*np.log1p(-p)).mean()
                    assert abs(ce-(np.logaddexp(0,logits)-y*logits).mean())<1e-9
                    checks.append(dict(model=model,q=q,seed=s,protocol=protocol,grad=grad,gap=gap))
    put(R/"check.json",dict(passed=True,utc=utc(),input_sha256=hashes,checks=checks))
    put(R/"graphs.json",[graph(ids,edges_for(ids,0,q),q) for q in PLANS])

def regressors(reach, lp, ptr, edges):
    margin=np.mean([abs(lp[ptr[i]+a]-lp[ptr[i]+b]) for i,a,b in edges])
    x=GRID/32
    return np.column_stack([np.ones(len(x)),x,x*x,np.full(len(x),reach),
                            np.full(len(x),margin),x*reach,x*margin])

def calibrate(models=MODELS):
    assert read(R/"check.json")["passed"]
    dev=read(DATA/"development.json")
    train={g["index"]:g for g in dev if g["split"]=="caltrain"}
    val=[g for g in dev if g["split"]=="calval"]
    for model in models:
        X=[]
        losses={protocol:[] for protocol in PROTOCOLS}
        for s in range(3):
            Z,ptr,lp=projected(model,s)
            ev=evaluation(val,Z,ptr,s,"soft")
            for ids in blocks("caltrain"):
                for q in OLD:
                    es=edges_for(ids,s,q)
                    A=design(Z,ptr,es)
                    X.append(regressors(graph(ids,es,q)["reach"],lp,ptr,es))
                    for protocol in PROTOCOLS:
                        y=training_labels(train,es,s,protocol)
                        losses[protocol].extend(score(ev,fitted(A,y,d)[0]).mean() for d in GRID)
        xx=np.concatenate(X)
        coef={p:np.linalg.lstsq(xx,v,rcond=1e-12)[0] for p,v in losses.items()}
        put(R/f"regression_{model}.json",dict(rows=len(xx),rank=int(np.linalg.matrix_rank(xx)),coef=coef))

def cone_forecasts(qs,part):
    pmfs=read(ORIG/"cones.json")["pmfs"]
    motifs={"C":[pmfs["cycle4"]],"P":[pmfs["path4"]],"M":[pmfs["edge"]]*2}
    for motif,seed in [("K",73104),("T",73105)]:
        if any(motif in PLANS[q] for q in qs):
            pmfs[motif]=component(MOTIFS[motif],seed)
            motifs[motif]=[pmfs[motif]]
    fc={}
    for q in qs:
        pmf=np.array([1.])
        for motif in PLANS[q]:
            for part in motifs[motif]:
                pmf=np.convolve(pmf,part)
        assert len(pmf)==q+1 and np.isclose(pmf.sum(),1)
        cdf=np.clip([2*sum(pmf[q-d+1::2]) for d in range(1,q+1)],0,1)
        median=int(np.flatnonzero(cdf>=.5)[0])+1
        fc[str(q)]=dict(integer=median,grid=int(GRID[np.argmin(abs(GRID-median))]),cdf=cdf)
        if q in OLD:
            old=read(ORIG/"cones.json")["families"][OLD[q]]
            assert np.allclose(old["cdf"],cdf) and fc[str(q)]["grid"]==old["peak"]
    put(R/f"cones_{part}.json",dict(pmfs=pmfs,forecasts=fc))
    return fc

def forecasts(qs,part,models=MODELS):
    fc=cone_forecasts(qs,part)
    rows=[]
    for model in models:
        coefs=read(R/f"regression_{model}.json")["coef"]
        cal=read(ORIG/f"calibration_{model}.json")
        for s in range(3):
            Z,ptr,lp=projected(model,s)
            for b,ids in enumerate(blocks("heldout")):
                for q in qs:
                    es=edges_for(ids,s,q)
                    g=graph(ids,es,q)
                    A=design(Z,ptr,es)
                    loc,_,_=han(Z,ptr,lp,ids,A)
                    xx=regressors(g["reach"],lp,ptr,es)
                    # 2/3 and 1 are the two original calibration reaches.
                    near="low" if np.rint(96*g["reach"])<=80 else "high"
                    for p in PROTOCOLS:
                        j=int(np.argmax(xx@coefs[p]))
                        rows.append(dict(model=model,q=q,seed=s,block=b,protocol=p,
                             rank=q,pairs=24,nodes=32,active_nodes=g["active_nodes"],
                             connectivity_regression=int(GRID[j]) if 0<j<len(GRID)-1 else None,
                             connectivity_multipref=cal[near+"_"+p]["peak"],fisher=loc,
                             separation=fc[str(q)]["grid"]))
    csvout(f"predictions_{part}.csv",rows)

def formal(qs,part,models=MODELS):
    assert read(R/"check.json")["passed"]
    if part=="extension":
        check = read(R/"reproduction.json")
        assert check["passed"] and set(models) <= {r["model"] for r in check["rows"]}
    forecasts(qs,part,models)
    heldout={g["index"]:g for g in read(DATA/"heldout_labels.json")}
    h=[g for g in read(DATA/"test_labels.json") if g["source"]=="human"]
    votes=sum(len(e["v"]) for g in h for e in g["edges"])
    assert len(h)==96 and votes==752 and blocks("heldout").shape==(12,8)
    assert all(e["soft"]==np.mean(e["v"]) for g in h for e in g["edges"])
    rows=[]
    for model in models:
        risks={q:np.empty((2,12,3,len(GRID),len(h))) for q in qs}
        max_grad=max_gap=0.
        for s in range(3):
            Z,ptr,_=projected(model,s)
            ev=evaluation(h,Z,ptr,s,"soft")
            for b,ids in enumerate(blocks("heldout")):
                for q in qs:
                    es=edges_for(ids,s,q)
                    A=design(Z,ptr,es)
                    for k,p in enumerate(PROTOCOLS):
                        y=training_labels(heldout,es,s,p)
                        for j,d in enumerate(GRID):
                            w,grad,gap=fitted(A,y,d)
                            risks[q][k,b,s,j]=score(ev,w)
                            max_grad=max(max_grad,grad)
                            max_gap=max(max_gap,gap)
        for q,risk in risks.items():
            assert np.isfinite(risk).all()
            np.save(DATA/f"risk_{model}_{q}.npy",risk)
            for k,p in enumerate(PROTOCOLS):
                row=peak(risk[k])
                rows.append(dict(model=model,q=q,protocol=p,**row))
        put(R/f"fit_check_{part}_{model}.json",dict(fits=len(qs)*2*36*len(GRID),max_grad=max_grad,max_gap=max_gap,test_prompts=len(h),votes=votes))
    put(R/f"observed_{part}.json",rows)
    if part=="original":
        passed=all(r["peak"]==EXPECTED[r["model"]][r["q"]][PROTOCOLS.index(r["protocol"])] for r in rows)
        put(R/"reproduction.json",dict(passed=passed,utc=utc(),rows=[dict(model=r["model"],q=r["q"],protocol=r["protocol"],observed=r["peak"],expected=EXPECTED[r["model"]][r["q"]][PROTOCOLS.index(r["protocol"])]) for r in rows]))
        assert passed,"Original peak check failed"
    print(part, "complete", utc(),flush=True)

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("check","original","extension"))
    parser.add_argument("--model", choices=MODELS, help="Refit only this model (check always checks both).")
    parser.add_argument("--rank", type=int, choices=(16,18,22), help="One extension design.")
    args = parser.parse_args()
    part = args.part
    if args.rank and part != "extension":
        parser.error("--rank applies only to extension")
    if args.model and part == "check":
        parser.error("This calculation uses both model sizes.")
    models = (args.model,) if args.model else MODELS
    if part=="check":
        check()
        print("Both models passed the original input and numerical checks.")
    elif part=="original":
        calibrate(models)
        formal(list(OLD),part,models)
    elif part=="extension":
        formal([args.rank] if args.rank else [16,18,22],part,models)
