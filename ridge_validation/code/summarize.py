"""Export selected ridge values and held-out loss curves from the refitted arrays."""
from collections import defaultdict
import pandas as pd
from common import GRID, L, PROT, RES, SPLITS, STUDIES, np, shard
from risk import CONDITIONS

def main():
    selected = []
    losses = defaultdict(list)
    for family, block, seed in STUDIES:
        with np.load(shard("risk", (family,block,seed))) as fit:
            for i, targets in enumerate(PROT):
                for j,(mode,rule) in enumerate(CONDITIONS):
                    if targets == "hard" and rule == "zero":
                        continue
                    for k,width in enumerate(GRID):
                        settings = dict(family=family,block=block,seed=seed,protocol=targets,mode=mode,rule=rule,d=width)
                        selected.append(dict(**settings, lam=L[fit["selected"][i,j,k]]))
                        for split in SPLITS:
                            losses[split,targets,mode,rule,family,width].append(fit[split][i,j,k].mean())
    curves = []
    for key, values in losses.items():
        finite = np.asarray(values)[np.isfinite(values)]
        curves.append(dict(zip(("split","protocol","mode","rule","family","d"),key)) |
                      dict(n=len(finite),mean=finite.mean() if len(finite) else None,
                           median=np.median(finite) if len(finite) else None))
    pd.DataFrame(selected).to_csv(RES/"selected_lambda.csv.gz",index=False)
    pd.DataFrame(curves).to_csv(RES/"loss_curves.csv.gz",index=False)

if __name__ == "__main__":
    main()
