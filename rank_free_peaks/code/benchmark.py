"""Rescore archived benchmark B prompt-level risks without a rank-dependent window."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from support import LABEL, read_json, write_csv, write_json


GRID = np.array([1, 4, 8, 16, 32, 64, 96, 128, 160, 192, 208, 224, 240, 248, 264, 280, 304, 352, 416, 528])
FAMILIES = {"4C3": 192, "C12": 264, "C3C9": 240}
CONDITIONS = {"smooth": (3, 0, 0.), "raw8": (1, 1, 1e-4), "hard": (2, 1, 1e-4)}


def evaluate(risk, draws, j, left, right):
    delta = risk[j] - risk[[left, right]]
    lowers = np.quantile(delta[:, draws].mean(-1), .025, axis=1)
    means = delta.mean(-1)
    passed = bool(np.all(means >= .02) and np.all(lowers > 0.))
    return passed, means, lowers


def candidate(risk, draws):
    if not np.isfinite(risk).all():
        return "unavailable", None, None, None, None
    j = int(np.argmax(risk.mean(-1)))
    if j < 2 or j + 2 >= len(GRID):
        return "boundary", j, None, None, None
    passed, means, lowers = evaluate(risk, draws, j, j - 2, j + 2)
    return ("peak" if passed else "shoulders"), j, (j - 2, j + 2), means, lowers


def check(draws):
    example = np.zeros((len(GRID), draws.shape[1]))
    for j in (0, 1, 2, 10, 18, 19):
        example[:] = 0
        example[j] = .025
        expected = "peak" if 2 <= j < len(GRID) - 2 else "boundary"
        assert candidate(example, draws)[:2] == (expected, j)
    example[10] = .019
    example[19] = 0
    assert candidate(example, draws)[0] == "shoulders"
    example[19, 0] = np.nan
    assert candidate(example, draws)[0] == "unavailable"


def main(benchmark):
    draws = np.random.default_rng(224240).integers(24, size=(2000, 24))
    check(draws)
    write_json("benchmark_check.json", dict(analysis=LABEL, synthetic_cases_passed=True))
    forecast_record = read_json(benchmark / "results/predictions.json")
    forecasts = {
        (r["family"], r["protocol"], r["ridge"], r["block"], r["seed"]): r
        for r in forecast_record["records"] if r["rule"].lower() == "rank"
    }
    original = Counter()
    rows = []
    for family, q in FAMILIES.items():
        for block in range(8):
            for seed in range(3):
                name = f"b24_{block}"
                with np.load(benchmark / f"data/heldout_fits/{name}_{seed}_{family}_raw.npz") as source:
                    risks = source["same_new"]
                    assert risks.shape == (6, 3, 20, 24)
                for condition, (i, k, lam) in CONDITIONS.items():
                    risk = risks[i, k]
                    status, j, sides, delta, lo = candidate(risk, draws)
                    forecast = forecasts[family, condition, lam, name, seed]
                    assert forecast["available"]
                    observed = int(GRID[j]) if status == "peak" else None
                    present = forecast["peak"] is not None
                    confusion = None if status == "unavailable" else (
                        ("TP" if present else "FN") if observed is not None else ("FP" if present else "TN")
                    )
                    side_widths = [int(GRID[s]) for s in sides] if sides else [None, None]
                    rows.append(dict(
                        family=family, protocol=condition, ridge=lam, block=block, seed=seed, q=q,
                        status=status, candidate=int(GRID[j]) if j is not None else None,
                        observed=observed, exact_q=observed == q, rank_forecast=forecast["peak"],
                        presence=confusion, left=side_widths[0], right=side_widths[1],
                        left_delta=delta[0] if sides else None, right_delta=delta[1] if sides else None,
                        left_lo=lo[0] if sides else None, right_lo=lo[1] if sides else None,
                    ))
                    # Reconstruct the published presence counts as an archive parity check.
                    l, r = [int(np.argmin(abs(GRID - q * f))) for f in (.7, 1.4)]
                    j0 = l + 1 + int(np.argmax(risk[l + 1:r].mean(-1)))
                    original[condition] += evaluate(risk, draws, j0, l, r)[0]
    assert original == {"smooth": 72, "raw8": 45, "hard": 10}, original
    summary = summarize(rows)
    write_csv("peak_instances.csv", rows)
    write_csv("peak_summary.csv", summary)
    write_json("benchmark_parity.json", dict(analysis=LABEL, original_window_presence=original))



def summarize(rows):
    summary = []
    for condition in CONDITIONS:
        for family in (*FAMILIES, "all"):
            scope = [r for r in rows if r["protocol"] == condition and (family == "all" or r["family"] == family)]
            statuses = Counter(r["status"] for r in scope)
            cf = Counter(r["presence"] for r in scope)
            summary.append(dict(
                protocol=condition, family=family, n=len(scope), peaks=statuses["peak"],
                exact_q=sum(r["exact_q"] for r in scope), no_peak=statuses["boundary"] + statuses["shoulders"],
                boundary=statuses["boundary"], unavailable=statuses["unavailable"],
                TP=cf["TP"], FP=cf["FP"], FN=cf["FN"], TN=cf["TN"],
            ))
    return summary

if __name__ == "__main__":
    import argparse
    import pandas as pd
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit",action="store_true",help="Recompute from the complete prompt-level fit cache.")
    if parser.parse_args().refit:
        main(root.parent/"frozen_benchmark")
    else:
        sys.path.insert(0,str(root.parent/"code/replay"))
        from compare_records import compare_frame
        instances = pd.read_csv(root/"results/peak_instances.csv").to_dict("records")
        summary = [{"analysis":LABEL,**row} for row in summarize(instances)]
        compare_frame(root/"results/peak_summary.csv",summary)
        for row in summary:
            if row["family"]=="all":
                print(row["protocol"],"peaks",row["peaks"],"at rank",row["exact_q"],"of",row["n"])
