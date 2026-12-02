"""Shared coupled designs and training-only feature transforms."""
from itertools import combinations
from scipy.special import softmax
from common import *
from fit import geometry,fit

FAMILIES=['low','high']
PROTOCOLS=['soft','hard']
PAIRS=list(combinations(range(4),2))
def block_edges(ids,seed,family):
    edges=[]
    for k,i in enumerate(ids):
        perm=np.random.default_rng([37210,seed,int(i)]).permutation(4)
        if family=='high': motif=[(0,1),(1,2),(2,3)]
        elif k%2: motif=[(0,1),(1,2),(2,3),(3,0)]
        else: motif=[(0,1),(2,3)]
        for a,b in motif:
            a,b=sorted((int(perm[a]),int(perm[b])))
            edges.append((int(i),a,b))
    return edges
def blocks(split):
    ids=[x['index'] for x in read(R/'splits.json') if x['split']==split]
    assert len(ids)%8==0
    return np.array(ids).reshape(-1,8)
def projected(model,seed):
    f=np.load(DATA/f'features_{model}.npz')
    X=f['X'].astype(float); ptr=f['ptr']
    cal=np.concatenate([X[ptr[i]:ptr[i+1]] for i in blocks('caltrain').ravel()])
    center=cal.mean(0); scale=np.sqrt(np.mean((cal-center)**2))
    z=np.random.default_rng(67100+seed).normal(size=(X.shape[1],max(GRID)))
    Q,T=np.linalg.qr(z,mode='reduced')
    basis=Q*np.sign(np.diag(T))
    assert np.max(abs(basis.T @ basis - np.eye(max(GRID))))<1e-12
    return (X-center)@basis/scale,ptr,f['lp']
def design(Z,ptr,edges):
    return np.array([Z[ptr[i]+a]-Z[ptr[i]+b] for i,a,b in edges])
def training_labels(table,edges,seed,protocol):
    vals=[]
    for i,a,b in edges:
        g=table[i]
        e=g['edges'][PAIRS.index((a,b))]
        assert (a,b)==(e['a'],e['b'])
        if protocol=='soft': vals.append(e['soft'])
        else:
            decisive=[v for v in e['v'] if v!=.5]
            vals.append(rng_edge(seed,g['p'],a,b).choice(decisive))
    return np.array(vals)
def graph_info(edges):
    ids=list(dict.fromkeys(i for i,a,b in edges))
    B=np.zeros((len(edges),4*len(ids)))
    for j,(i,a,b) in enumerate(edges):
        B[j,4*ids.index(i)+a]=1
        B[j,4*ids.index(i)+b]=-1
    q=int(np.linalg.matrix_rank(B))
    from scipy.sparse.csgraph import connected_components
    c,lab=connected_components(abs(B.T@B),directed=False)
    cnt=np.bincount(lab)
    assert q==len(lab)-c and (abs(B).sum(0)>0).all()
    return dict(q=q,m=len(B),n=len(lab),components=c,reach=float((cnt*(cnt-1)).sum()/(len(ids)*12)),degree=abs(B).sum(0))
def han(Z,ptr,lp,ids,A):
    root=[]
    for i in ids:
        X=Z[ptr[i]:ptr[i+1]]
        prob=softmax(lp[ptr[i]:ptr[i+1]])
        root.extend((X-prob@X)*np.sqrt(prob[:,None]/len(ids)))
    root=np.array(root)
    scores=[]; uncovered=[]
    for d in GRID:
        u,s,vt=geometry(A[:,:d])
        inside=root[:,:d]@vt.T
        scores.append(4*len(A)*np.sum((inside/s)**2))
        tr=np.sum(root[:,:d]**2)
        uncovered.append(max(0,1-np.sum(inside**2)/tr) if tr else 0)
    # First width within a relative 1e-8 of the maximal score, as in the other experiments; the maximum itself
    # falls at a rounding-dependent width once the score is constant (Proposition 18).
    s=np.asarray(scores); j=int(np.flatnonzero(s>=s.max()*(1-1e-8))[0])
    return (int(GRID[j]) if 0<j<len(GRID)-1 else None),scores,uncovered
def evaluation(table,Z,ptr,seed,kind):
    D=[]; y=[]; starts=[]; lengths=[]
    for g in table:
        starts.append(len(y)); lengths.append(len(g['edges']))
        i=g['index']
        for e in g['edges']:
            a,b=e['a'],e['b']
            D.append(Z[ptr[i]+a]-Z[ptr[i]+b])
            if kind=='single':
                y.append(rng_edge(seed,g['p'],a,b).choice(e['v']))
            else: y.append(e[kind])
    return np.array(D), np.array(y), np.array(starts),np.array(lengths)
def score(evalset,w):
    D,y,starts,lengths=evalset
    z=D[:,:len(w)]@w
    ce=np.logaddexp(0,z)-y*z
    return np.add.reduceat(ce,starts)/lengths
def fitted(A,y,d):
    g=geometry(A[:,:d])
    w,obj,grad,c=fit(g,y,1e-4)
    # Independent cold start, double iteration cap; also verify ambient objective and gradient.
    w2,obj2,g2,c2=fit(g,y,1e-4,limit=160)
    from scipy.special import expit
    z=A[:,:d]@w
    v=np.mean(np.logaddexp(0,z)-y*z)+5e-5*(w@w)
    G=np.linalg.norm(A[:,:d].T@(expit(z)-y)/len(y)+1e-4*w)
    gap=max(abs(v-obj),abs(obj-obj2))
    assert max(G,grad,g2)<1e-7 and gap<1e-7
    return w,float(max(G,grad,g2)),float(gap)

