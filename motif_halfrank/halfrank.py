"""Corollary 6: critical ratio at zero signal as the expected rank of a random half of the comparisons.
Checks the triangle, doubled path and the two simple graphs of Appendix D, then searches connected simple
graphs on 5-6 items with at most 8 comparisons for pairs with equal counts, rank and degree sequence."""
import itertools
from fractions import Fraction as F
def comps(n,edges):
    p=list(range(n))
    def f(x):
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    c=n
    for a,b in edges:
        ra,rb=f(a),f(b)
        if ra!=rb: p[ra]=rb; c-=1
    return c
def alpha(n,E):
    c=comps(n,E); q=n-c
    s=sum(n-comps(n,[E[i] for i in range(len(E)) if mask>>i&1]) for mask in range(1<<len(E)))
    return F(s,2**len(E))/q, q
# examples
tri=[(0,1),(1,2),(0,2)]; print("triangle",alpha(3,tri))
print("doubled path",alpha(3,[(0,1),(1,2),(1,2)]))
print("tri+tail",alpha(5,tri+[(2,3),(3,4)]))
print("square+leaf",alpha(5,[(0,1),(1,2),(2,3),(3,0),(0,4)]))
# search connected simple graphs, n<=6, m<=8: same (n,m,q,degree seq), max alpha gap
for n in (5,6):
    pairs=list(itertools.combinations(range(n),2))
    for m in range(n-1,9):
        groups={}
        for E in itertools.combinations(pairs,m):
            if comps(n,E)!=1: continue
            deg=tuple(sorted((sum(v in e for e in E) for v in range(n)),reverse=True))
            a,q=alpha(n,list(E))
            g=groups.setdefault(deg,{})
            g.setdefault(a,E)
        for deg,g in groups.items():
            if len(g)>1:
                lo,hi=min(g),max(g)
                print(n,m,deg,float(lo),float(hi),f"{lo}..{hi}",g[lo],g[hi])
