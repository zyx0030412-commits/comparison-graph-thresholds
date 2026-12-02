"""Fit the two original designs from the exact per-edge targets in the released ledgers."""
import argparse
import csv
from collections import defaultdict

import numpy as np
from study import (GRID, OLD, ORIG, PROTOCOLS, R, blocks, design, digest,
                   edges_for, evaluation, fitted, peak, projected, put, score)


def run(model):
    training = defaultdict(list)
    with (ORIG/"training_votes.csv").open() as f:
        for row in csv.DictReader(f):
            training[row["family"],row["protocol"],int(row["block"]),int(row["seed"])].append(
                ((int(row["prompt"]),int(row["a"]),int(row["b"])),float(row["y"])))
    test = defaultdict(list)
    votes = 0
    with (ORIG/"test_aggregates.csv").open() as f:
        for row in csv.DictReader(f):
            if row["source"] == "human":
                test[int(row["index"])].append(dict(a=int(row["a"]), b=int(row["b"]), soft=float(row["soft"])))
                votes += int(row["votes_or_criteria"])
    assert len(test) == 96 and votes == 752
    table = [dict(index=i, edges=es) for i,es in sorted(test.items())]
    records = []
    for q,family in OLD.items():
        risks = np.empty((2,12,3,len(GRID),len(table)))
        for s in range(3):
            Z,ptr,_ = projected(model,s)
            ev = evaluation(table,Z,ptr,s,"soft")
            for b,ids in enumerate(blocks("heldout")):
                edges = edges_for(ids,s,q)
                A = design(Z,ptr,edges)
                for k,protocol in enumerate(PROTOCOLS):
                    es,y = zip(*training[family,protocol,b,s], strict=True)
                    assert list(es) == edges
                    for j,d in enumerate(GRID):
                        risks[k,b,s,j] = score(ev, fitted(A,np.asarray(y),d)[0])
        for k,protocol in enumerate(PROTOCOLS):
            records.append(dict(model=model,q=q,protocol=protocol,**peak(risks[k])))

    for row in records:
        print(model,row["q"],row["protocol"],"peak",row["peak"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("05","15"), default="05")
    run(parser.parse_args().model)
