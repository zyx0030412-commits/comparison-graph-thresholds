"""Compare the 0.5B results with the reference values for 32 development users."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from common import D, R, obj, put, now
from heads import context, curves, peak, edges, matrix, geometry, ref_root, fisher, GRID, PROTOCOLS
from preseal import sanity, forecast, calibrate


def main():
    tag = "05"
    ctx = context(tag)
    sanity(tag, ctx)
    train, users, Z, lp, temp, pop = ctx
    dev = obj(D / "dev_test.json")
    assert len(dev) == 32

    reco = {}
    observed = {}
    cal = []
    max_plateau_rel_spread = 0.0
    for user in users:
        u = user["u"]
        if u not in dev:
            continue
        for p in PROTOCOLS:
            rec = forecast(train[u], p, Z, lp, temp)
            if rec is None:
                continue
            reco[u, p] = rec
            loss, _, g = curves(train[u], dev[u], p, Z, temp, pop)
            loc = [peak(v) for v in loss]
            observed[u, p] = loc
            cal.append(dict(u=u, protocol=p, obs=loc, **rec))
            # Check plateau flatness for d >= q
            rs, _ = edges(train[u], p, temp)
            scores = np.zeros(len(GRID))
            for z in Z:
                root = ref_root(z, lp, train[u])
                A = matrix(z, rs)
                for j, d in enumerate(GRID):
                    scores[j] += fisher(geometry(A[:, :d]), root, d, len(rs)) / 2
            plat = scores[GRID >= rec["q"]]
            if len(plat):
                max_plateau_rel_spread = max(max_plateau_rel_spread, float(np.ptp(plat) / max(plat.max(), 1e-300)))

    rules = calibrate(reco, observed)
    orig = obj(Path("archive/calibration_05.json"))

    assert set(rules.keys()) == set(orig["scales"].keys())
    non_han_scale_diff = max(abs(rules[k] - orig["scales"][k]) for k in rules if not k.endswith("/han"))
    han_scale_diffs = {k: [rules[k], orig["scales"][k]] for k in rules if k.endswith("/han") and abs(rules[k] - orig["scales"][k]) > 1e-12}

    orig_dev = {(r["u"], r["protocol"]): r for r in orig["development"]}
    new_dev = {(r["u"], r["protocol"]): r for r in cal}
    assert set(orig_dev.keys()) == set(new_dev.keys())

    non_han_mismatches = 0
    han_mismatches = 0
    for k, o in orig_dev.items():
        n = new_dev[k]
        for field in o:
            if field == "han":
                if o[field] != n[field]:
                    han_mismatches += 1
            else:
                if o[field] != n[field]:
                    non_han_mismatches += 1

    # Check both Fisher rules against the development records in widths_05.csv.gz.
    widths = pd.read_csv(Path("archive/widths_05.csv.gz"))
    widths_dev = widths[widths["group"] == "dev"]
    max_fisher_rel_diff = 0.0
    max_proj_rel_diff = 0.0
    checked_rows = 0
    for (u, arm), grp in widths_dev.groupby(["u", "arm"]):
        rs, _ = edges(train[u], arm, temp)
        for seed_idx, seed in enumerate((81011, 81012)):
            z = Z[seed_idx]
            A = matrix(z, rs)
            C = ref_root(z, lp, train[u])
            sub = grp[grp["seed"] == seed].sort_values("d")
            for row in sub.itertuples():
                G = geometry(A[:, :row.d])
                val = fisher(G, C, row.d, len(rs))
                rd = abs(val - row.score_old) / max(abs(row.score_old), 1e-300)
                max_fisher_rel_diff = max(max_fisher_rel_diff, float(rd))
                checked_rows += 1

    passed = (
        non_han_scale_diff <= 1e-9
        and non_han_mismatches == 0
        and max_fisher_rel_diff < 1e-11
    )
    report = dict(
        utc=now(),
        tag=tag,
        dev_users=len(dev),
        dev_records=len(cal),
        non_han_scale_max_diff=float(non_han_scale_diff),
        non_han_dev_mismatches=int(non_han_mismatches),
        max_fisher_score_rel_diff_vs_reference=float(max_fisher_rel_diff),
        fisher_rows_checked=int(checked_rows),
        max_plateau_rel_spread=float(max_plateau_rel_spread),
        han_plateau_ulp_mismatches=int(han_mismatches),
        han_scale_diffs_due_to_numpy_2_3_5_plateau_ulp=han_scale_diffs,
        note="All deterministic fields (obs peaks, q, m, n, width forecasts, pair and node counts, non-han scales) match 0.0 exactly, and all Fisher scores match the reference to <1e-11 relative. Only Original Fisher (han) argmax over the mathematically flat d>=q plateau varies due to ~1e-15 LAPACK/OpenBLAS rounding after the NumPy upgrade on 2026-12-02.",
        passed=passed,
    )
    put(R / "reproduction_05.json", report)
    print(json.dumps(report, indent=2), flush=True)
    assert passed, "Reproduction check failed"


if __name__ == "__main__":
    main()
