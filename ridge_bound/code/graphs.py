"""Independent integer checks by spanning subgraphs and directed SCCs."""
import csv
import json
import time
from itertools import combinations, product
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import networkx as nx

OUT = Path(__file__).resolve().parents[1] / "results"


def chamber_sum(rank, hyperplanes, regions):
    # Total top angle = 1. Facet angles sum to one per distinct hyperplane.
    # For each non-subspace cone, even and odd masses both equal 1/2.
    if rank == 0:
        assert regions == 1
        return [1]
    assert regions % 2 == 0
    half = regions // 2
    if rank == 1:
        assert regions == 2
        return [1, 1]
    if rank == 2:
        return [half-1, half, 1]
    assert rank == 3
    return [half-hyperplanes, half-1, hyperplanes, 1]


def check(n, edges):
    nodes = range(n)
    q = n-1   # Connected test graphs only.
    multiplicities = defaultdict(lambda: defaultdict(int))
    counts = dict(acyclic=0, never=0, partial=0)
    for signs in product([0,1], repeat=len(edges)):
        D = nx.DiGraph()
        D.add_nodes_from(nodes)
        D.add_edges_from((v,u) if sign else (u,v) for (u,v),sign in zip(edges,signs))
        blocks = tuple(sorted(tuple(sorted(s)) for s in nx.strongly_connected_components(D)))
        ids = {u:i for i,b in enumerate(blocks) for u in b}
        cross = tuple(sorted({(ids[u], ids[v]) for u,v in D.edges if ids[u]!=ids[v]}))
        multiplicities[blocks][cross] += 1
        counts["acyclic" if len(blocks)==n else "never" if len(blocks)==1 else "partial"] += 1
    by_scc = [0]*(q+1)
    for blocks,freq in multiplicities.items():
        assert len(set(freq.values())) == 1
        rank = len(blocks)-1
        example = next(iter(freq))
        vols = chamber_sum(rank,len(example),len(freq))
        if rank == q:
            chamber = vols
        for i,v in enumerate(vols):
            by_scc[i] += v*freq[example]
    signed = [0]*(q+1)
    unsigned = [0]*(q+1)
    for bits in product([0,1], repeat=len(edges)):
        H = nx.Graph()
        H.add_nodes_from(nodes)
        H.add_edges_from(e for e,b in zip(edges,bits) if b)
        k = nx.number_connected_components(H)-1
        signed[k] += (-1)**sum(bits)
        unsigned[k] += 1
    assert [abs(x) for x in signed] == chamber
    assert unsigned == by_scc
    assert sum((-1)**i*v for i,v in enumerate(unsigned)) == counts["never"]
    denom = 2**len(edges)
    return dict(m=len(edges),q=q,centered_chi=signed,chamber_sum=chamber,
                all_sum=unsigned,all_mean=[str(Fraction(v,denom)) for v in unsigned],
                never_probability=str(Fraction(counts["never"],denom)), **counts)


if __name__ == "__main__":
    start = time.process_time()
    assert check(2,[(0,1)])["all_sum"] == [1,1]
    cycle = [(0,1),(1,2),(2,3),(3,0)]
    spec = {"C3":(3,list(combinations(range(3),2))),"C4":(4,cycle),
            "C4+chord":(4,cycle+[(0,2)]),"K4":(4,list(combinations(range(4),2)))}
    rows = {name:check(*args) for name,args in spec.items()}
    (OUT/"graphs.json").write_text(json.dumps({"graphs":rows,"cpu_seconds":time.process_time()-start},indent=2))
    with (OUT/"graphs.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["graph",*next(iter(rows.values()))])
        writer.writeheader()
        for name,row in rows.items():
            writer.writerow(dict(graph=name,**row))

