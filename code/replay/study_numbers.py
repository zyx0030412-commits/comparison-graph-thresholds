"""Read-only CPU replay of the mechanism, five-design and fair-vote/ridge results."""
import json
from pathlib import Path

import numpy as np
import csv
import gzip
from records import ROOT

FIVE=ROOT/"multipref_designs/results"
MODELS=(("05","0.5B"),("15","1.5B"))
RANKS=(16,18,20,22,24)

def rows(path):
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))

def mechanism():
    directory = ROOT / "mechanism/results"
    a = rows(directory / "A.csv.gz")
    trajectories = {}
    for r in a:
        if r["d"] == r["q"]:
            key = r["family"], r["block"], r["seed"]
            trajectories.setdefault(key, []).append(tuple(float(r[k]) for k in ("alpha","a_norm","loss")))
    falling = 0
    for trajectory in trajectories.values():
        path = np.array(sorted(trajectory))
        assert len(path) == 5
        falling += int((np.diff(path[:,1:], axis=0) < 0).all())
    zeros = [r for r in a if float(r["alpha"]) == 1]
    print("Mechanism A | strictly decreasing", falling, "/", len(trajectories))
    print("Full cancellation | max head", max(float(r["head_norm"]) for r in zeros),
          "| max optimum",max(float(r["a_norm"]) for r in zeros),"| peak rows",sum(bool(r["peak"]) for r in zeros))
    b = [r for r in rows(directory / "B.csv") if r["d"] == r["q"]]
    for label in ("oracle","smooth"):
        group = [r for r in b if r["label"] == label]
        print("Mechanism B |", label, "| at rank", sum(r["peak"] == r["q"] for r in group),
              "| any peak", sum(bool(r["peak"]) for r in group), "/",len(group),
              "| b range", min(float(r["b_norm"]) for r in group), max(float(r["b_norm"]) for r in group))
    c = rows(directory / "C.csv.gz")
    for family in ("4C3","C12"):
        group = [r for r in c if r["family"] == family]
        estimates = []
        for offset in (-16,0,16):
            subset = [r for r in group if int(r["d"])-int(r["q"]) == offset]
            assert len({r["projection_seed"] for r in subset}) == len(subset) == 512
            x = np.sort([float(r["null_loss"]) for r in subset])
            estimates.append(32/np.log(x[-32:]/x[-33]).sum())
        print("Mechanism C |",family,"| n",len(subset),"| Hill (-16,0,+16)",*(f"{v:.6f}" for v in estimates),
              "| flank/center",*(f"{estimates[i]/estimates[1]:.4f}" for i in (0,2)))


def slopes():
    scores = {(r["model"],int(r["q"]),r["protocol"]):int(r["peak"]) for r in rows(FIVE/"peaks.csv")}
    boot = rows(FIVE / "bootstrap.csv")
    for model, size in MODELS:
        for subset, ranks in (("full", RANKS), ("active32", RANKS[1:])):
            q = np.array(ranks)
            x = q - q.mean()
            peaks = np.array([scores[model,i,"soft"] for i in q])
            beta = peaks @ x / (x @ x)
            group = [r for r in boot if r["model"] == model and r["subset"] == subset]
            assert sorted(int(r["rep"]) for r in group) == list(range(2000))
            y = np.array([[int(r[f"argmax_q{i}"]) for i in q] for r in group])
            draws = y @ x / (x @ x)
            np.testing.assert_allclose(draws, [float(r["slope"]) for r in group],atol=1e-12)
            lo, hi = np.percentile(draws,[2.5,97.5])
            print(f"Five designs | {size} {subset} | slope {beta:.2f} [{lo:.2f}, {hi:.2f}] | intercept {peaks.mean()-beta*q.mean():.1f}")


def theory():
    directory = ROOT / "ridge_bound/results"
    graphs = json.loads((directory / "graphs.json").read_bytes())["graphs"]
    for name, graph in graphs.items():
        print("Fair votes |",name,"| all",graph["all_sum"],"| acyclic",graph["chamber_sum"],
              "| orientations",2**graph["m"],"| acyclic count",graph["acyclic"],"| never",graph["never"])
    for q in (24,96):
        records = rows(directory / f"designs_q{q}.csv.gz")
        seeds = sorted({r["seed"] for r in records})
        grid = sorted({float(r["lambda"]) for r in records})
        assert len(seeds) == 2000 and len(grid) == 20 and len(records) == 40000
        paired = {(r["seed"],float(r["lambda"])): r for r in records}
        assert len(paired) == len(records)
        x = -np.log(grid[:5])
        x -= x.mean()
        for metric in ("norm","R0"):
            prediction = np.sqrt(q/2)*np.log(4)/np.sqrt(2*np.pi)
            if metric == "R0":
                prediction /= np.sqrt(np.pi)
            for loss in ("BT","LS"):
                y = np.array([[float(paired[seed,lam][loss+"_"+metric]) for lam in grid[:5]] for seed in seeds])
                per_seed = y @ x / (x @ x)
                slope = per_seed.mean()
                half = 1.96 * per_seed.std(ddof=1)/np.sqrt(len(seeds))
                print(f"Ridge | q={q} {loss} {metric} | slope {slope:.6f} [{slope-half:.6f}, {slope+half:.6f}] | theory {prediction:.6f}")


if __name__ == "__main__":
    mechanism()
    slopes()
    theory()
