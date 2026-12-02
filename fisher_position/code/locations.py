"""Locate maxima and plateaus on the saved forecast curves."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT.parent/"code/replay"))
from compare_records import compare_frame
DATA = ROOT.parent / "frozen_benchmark/results"

def save(name, table):
    compare_frame(ROOT/"results"/name,table)

def main():
    forecast_record = json.loads((DATA/"predictions.json").read_bytes())
    grid = np.array(forecast_record["grid"])
    keys = ["family", "block", "seed", "protocol", "ridge", "rule"]
    scores = pd.read_csv(DATA / "predictor_errors.csv").set_index(keys)
    coverage = pd.read_csv(DATA / "han_coverage.csv").query("d == @grid.max()")
    coverage = coverage.set_index(["block", "seed", "family", "reduced_budget"])
    cycles = {"4C3": [3]*4, "C12": [12], "C3C9": [3,9], "2C6": [6,6]}
    rows = []
    for rec in forecast_record["records"]:
        fam, name, seed = rec["family"], rec["block"], rec["seed"]
        block = int(name.split("_")[1])
        budget = rec["protocol"] == "raw8_budget"
        q = 24 * (12 - len(cycles[fam]))
        if budget:
            # Each component is a simple cycle. A full retained cycle loses one rank.
            rng = np.random.default_rng([83100+seed, 96+24*block, 24, 8])
            mask = np.zeros(288, dtype=bool)
            mask[rng.choice(288, 36, replace=False)] = True
            parts = np.split(mask.reshape(24,12), np.cumsum(cycles[fam])[:-1], axis=1)
            q = 36 - sum(part.all(axis=1).sum() for part in parts)
        assert q == coverage.loc[(name,seed,fam,int(budget)), "design_rank"]
        vals = np.asarray(rec["curve"], dtype=float)
        available = np.isfinite(vals).all()
        assert available == rec["available"]
        tops = grid[vals == np.max(vals)] if available else np.array([])
        key = (fam,block,seed,rec["protocol"],rec["ridge"],rec["rule"])
        score = scores.loc[key]
        qualifies = rec["peak"] is not None
        assert (qualifies and score.pred == rec["peak"]) or (not qualifies and pd.isna(score.pred))
        rows.append(dict(zip(keys,key), q=q, heldout_family=fam!="2C6", available=available,
                         full_grid_maxima=" ".join(map(str,tops)), unique_at_q=(len(tops)==1 and tops[0]==q) if available else None,
                         plateau_from_q=(len(tops)>1 and tops[0]==q and grid[np.where(grid==q)[0][0]+1]==tops[1]) if available else None,
                         saved_peak=rec["peak"], qualifies=qualifies, known=score.known,
                         observed_peak=score.obs, saved_relative_error=score.rel_error,
                         first_max_relative_error=abs(tops[0]-score.obs)/score.obs if len(tops) and pd.notna(score.obs) else None,
                         slope_hit=score.correct_sign))
    table = pd.DataFrame(rows)
    assert len(table)==len(scores)==10368 and not table.duplicated(keys).any()
    save("peak_instances.csv.gz", table)
    main = table.query("heldout_family and protocol == 'smooth' and ridge == 0")
    assert len(main)==432 and (main.observed_peak==main.q).all()
    out = main.groupby("rule").agg(unique=("unique_at_q","sum"),plateau=("plateau_from_q","sum"),
            reported=("qualifies","sum"),error=("saved_relative_error","median"),
            first_max_error=("first_max_relative_error","median"),slope_hits=("slope_hit","sum"))
    save("peak_summary.csv", out.reset_index())



if __name__ == "__main__":
    main()
