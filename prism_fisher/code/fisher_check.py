"""Fixed incidence map, projection trace, and original floating-point trace."""
import sys
from shared import *
from heads import context, edges, matrix, geometry, fisher, ref_root, peak
from graphs import components
from scipy.special import softmax

def incidence_map(events,condition,temp,lp):
    # Each local graph contains a star at the anchor. Map each node minus the
    # anchor to its signed edge coordinate. This also works for repeated nodes
    # across turns because columns index edge occurrences in training order.
    blocks=[]
    for ev in events:
        ns=ev["ns"]
        pairs,_=edges([ev],condition,temp)
        anchor=ev["w"] if condition=="H" else ns[0]
        ix={tuple(sorted(e)):j for j,e in enumerate(pairs)}
        dif=np.zeros((len(ns),len(pairs)))
        for i,node in enumerate(ns):
            if node==anchor: continue
            j=ix[tuple(sorted((node,anchor)))]
            dif[i,j]=1 if pairs[j][0]==node else -1
        p=softmax(lp[ns])
        # Avoid subtracting two near-unit probabilities at dominant nodes.
        blocks.append(np.array([p@(v-dif) for v in dif])*np.sqrt(p[:,None]/len(events)))
    from scipy.linalg import block_diag
    return block_diag(*blocks)

def interior(j):
    return int(GRID[j]) if 0<j<len(GRID)-1 else None

def check(u):
    train,_,Z,lp,temp,_=ctx
    summ=[]; detail=[]; forecasts=[]
    for condition in CONDITIONS:
        events=train[u]
        rows,y=edges(events,condition,temp)
        B,labs,q=components(rows)
        m=len(rows)
        K=incidence_map(events,condition,temp,lp)
        # Apply the incidence to full features before truncation/projection.
        bf=matrix(X,rows); rbf=len(geometry(bf)[1])
        assert q==len(geometry(B)[1])
        vals=[]
        for seed,z in zip(SEEDS,Z):
            A=matrix(z,rows); C=ref_root(z,lp,events)
            ka=K@A
            ranks=[]; orig=[]; proj=[]; residual=[]
            for d in GRID:
                G=geometry(A[:,:d])
                ranks.append(len(G[1]))
                orig.append(fisher(G,C,d,m))
                proj.append(float(4*m*np.sum((K@G[0])**2)))
                residual.append(np.linalg.norm(C[:,:d]-ka[:,:d])/max(np.linalg.norm(C[:,:d]),1e-300))
            o=np.array(orig); p=np.array(proj); ranks=np.array(ranks)
            vals.append([o,p])
            for j,d in enumerate(GRID):
                detail.append(dict(tag=tag,u=u,group=groups[u],condition=condition,seed=seed,d=d,q=q,rank_BF=rbf,rank_A=ranks[j],
                                   score_old=o[j],score_projector=p[j],C_rel=residual[j]))
            def spread(a):
                t=a[GRID>=q]
                return float(np.ptp(t)/max(t.max(),1e-300)) if len(t) else None
            maxreldiff=float(np.max(abs(o-p)/np.maximum(np.maximum(o,p),1e-300)))
            sat=GRID[ranks==rbf]
            summ.append(dict(tag=tag,u=u,group=groups[u],condition=condition,seed=seed,q=q,m=m,n=len(labs),rank_BF=rbf,
                             saturation=int(sat[0]) if len(sat) else None,rank_nested=bool(all(np.diff(ranks)>=0)),
                             monotone_tol=bool(np.all(np.diff(p)>=-1e-12*max(p))),spread_old=spread(o),spread_projector=spread(p),
                             rel_diff=maxreldiff,C_rel=max(residual),old_argmax=int(GRID[np.argmax(o)]),projector_argmax=int(GRID[np.argmax(p)])))
        orig,proj=np.array(vals).mean(axis=0)
        j=np.argmax(orig)
        stable={eps:interior(np.flatnonzero(proj>=(1-eps)*max(proj))[0]) for eps in [1e-6,1e-8,1e-10]}
        old=interior(j)
        arc=archive[u,condition]
        assert old==arc["han"] and (q,m,len(labs))==(arc["q"],arc["m"],arc["n"]),(tag,u,condition,old,arc["han"])
        forecasts.append(dict(tag=tag,u=u,group=groups[u],condition=condition,q=q,rank=q,pair=m,node=len(labs),old=old,
                              argmax=int(GRID[j]),stable=stable[1e-8],eps6=stable[1e-6],eps10=stable[1e-10],
                              sep=arc["proposed"] if condition=="H" else None))
    return summ,detail,forecasts

def init(model):
    global tag,ctx,groups,archive,X
    tag=model; ctx=context(tag)
    groups={r["u"]:r["group"] for r in ctx[1]}
    X=np.load(f"data/features_{tag}.npz")["X"].astype(float)
    dd=obj(ARCH/f"calibration_{tag}.json")["development"]
    archive={(r["u"],r["protocol"]):r for r in dd}
    if sys.argv[1]=="full":
        archive.update({(r["u"],r["protocol"]):r for r in obj(ARCH/f"predictions_{tag}.json")})

if __name__=="__main__":
    import os
    os.chdir(ROOT.parent/"prism")
    for tag in ("05","15"):
        init(tag)
        if sys.argv[1]=="check":
            for u in sorted(k for k,v in groups.items() if v=="dev")[:4]:
                s,_,_=check(u)
                assert all(r["C_rel"]<1e-8 and r["rel_diff"]<1e-7 and r["rank_nested"] for r in s), s
            print("projection check passed",tag)
        else:
            assert (OUT/"dev_lock.json").exists()
            results=parallel(check,sorted(groups))
            for j,name in enumerate(("geometry","widths","forecast")):
                write_rows(OUT/f"{name}_{tag}.csv.gz",[row for l in results for row in l[j]])

