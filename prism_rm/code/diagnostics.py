"""Evaluate reward scores and forecast errors on PRISM."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from common import D, R, obj, put, now
from heads import edges, ce, accuracy

RESULTS = R
ARCH = Path("archive")


def boot_mean_ci(arr, seed=81031, draws=5000):
    v = np.asarray(arr, dtype=float)
    ix = np.random.default_rng(seed).integers(len(v), size=(draws, len(v)))
    vals = v[ix].mean(axis=1)
    return [float(v.mean()), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def zeroshot_diagnostic(tag):
    scores = np.load(D / f"rm_score_{tag}.npy").astype(float)
    train = obj(D / "train.json")
    blind = obj(D / "blind_test.json")
    users = obj(R / "users.json")
    dev_ids = sorted(u["u"] for u in users if u["group"] == "dev")
    blind_ids = sorted(u["u"] for u in users if u["group"] == "blind")
    assert len(dev_ids) == 32 and len(blind_ids) == 128

    # Fit single inverse temperature beta on 32 dev users' training comparisons (single choices) ONLY
    dev_diffs = []
    dev_y = []
    for u in dev_ids:
        rr, y = edges(train[u], "H", 1.0)
        a, b = np.asarray(rr, dtype=int).T
        dev_diffs.append(scores[a] - scores[b])
        dev_y.append(y)
    dev_d = np.concatenate(dev_diffs)
    dev_y = np.concatenate(dev_y)

    def dev_nll(beta):
        return float(ce(beta * dev_d, dev_y).mean())

    res = minimize_scalar(dev_nll, bounds=(-5.0, 5.0), method="bounded")
    beta = float(res.x)
    dev_acc = float(accuracy(beta * dev_d, dev_y).mean())

    # Evaluate on 128 evaluation users' held-out test comparisons (blind_test.json, single choices)
    user_nlls = []
    user_accs = []
    all_nlls = []
    all_accs = []
    for u in blind_ids:
        er, ey = edges(blind[u], "H", 1.0)
        a, b = np.asarray(er, dtype=int).T
        z = beta * (scores[a] - scores[b])
        nl = ce(z, ey)
        ac = accuracy(z, ey)
        user_nlls.append(float(nl.mean()))
        user_accs.append(float(ac.mean()))
        all_nlls.append(nl)
        all_accs.append(ac)

    all_nlls = np.concatenate(all_nlls)
    all_accs = np.concatenate(all_accs)
    user_gain = np.log(2.0) - np.asarray(user_nlls)

    return dict(
        tag=tag,
        dev_users=len(dev_ids),
        dev_train_pairs=int(len(dev_y)),
        fitted_beta=beta,
        fitted_temperature=(1.0 / beta if abs(beta) > 1e-12 else None),
        dev_train_nll=float(res.fun),
        dev_train_acc=dev_acc,
        eval_users=len(blind_ids),
        eval_test_pairs=int(len(all_accs)),
        user_mean_nll=boot_mean_ci(user_nlls),
        user_mean_acc=boot_mean_ci(user_accs),
        user_gain_over_log2=boot_mean_ci(user_gain),
        pair_weighted_nll=float(all_nlls.mean()),
        pair_weighted_acc=float(all_accs.mean()),
    )


def evaluate_criteria(tag):
    ls = pd.read_csv(RESULTS / f"learning_summary_{tag}.csv")
    lp = pd.read_csv(RESULTS / f"learning_paired_{tag}.csv")
    ps = pd.read_csv(RESULTS / f"peak_summary_{tag}.csv")
    lu = pd.read_csv(RESULTS / f"learning_users_{tag}.csv.gz")

    # S1: population head, rating targets (condition S), width 32, evaluation users: mean accuracy >= 60%
    pop_s = lu[(lu["arm"] == "S") & (lu["mode"] == "pure") & (lu["d"] == 32) & (lu["method"] == "population")].sort_values("u")
    assert len(pop_s) == 128
    s1_acc_ci = boot_mean_ci(pop_s["acc"].values)
    s1_nll_ci = boot_mean_ci(pop_s["nll"].values)
    s1_pass = bool(s1_acc_ci[0] >= 0.60)

    # S2: residual personal head with global ridge (S, residual, d=32) has lower mean nll than population head,
    # with paired bootstrap 95% CI over users (5,000 draws) excluding zero.
    res_g = lu[(lu["arm"] == "S") & (lu["mode"] == "residual") & (lu["d"] == 32) & (lu["method"] == "global")].sort_values("u")
    res_p = lu[(lu["arm"] == "S") & (lu["mode"] == "residual") & (lu["d"] == 32) & (lu["method"] == "population")].sort_values("u")
    assert np.array_equal(res_g["u"].values, res_p["u"].values) and len(res_g) == 128
    # Positive delta = population_nll - residual_global_nll (gain of residual over population)
    delta_nll = res_p["nll"].values - res_g["nll"].values
    s2_delta_ci = boot_mean_ci(delta_nll)
    # Cross-check with learning_paired_<tag>.csv
    lp_row = lp[(lp["arm"] == "S") & (lp["mode"] == "residual") & (lp["d"] == 32) & (lp["method"] == "global") & (lp["ref"] == "population") & (lp["metric"] == "nll")].iloc[0]
    assert abs(lp_row["mean"] - s2_delta_ci[0]) < 1e-12 and abs(lp_row["lo"] - s2_delta_ci[1]) < 1e-12
    s2_pass = bool(s2_delta_ci[0] > 0 and s2_delta_ci[1] > 0)

    # L1: rating targets (S), pure heads, uncalibrated rank forecast: median relative error <= 10% and exact peak hits >= 60 of 128
    l1_row = ps[(ps["arm"] == "S") & (ps["mode"] == "pure") & (ps["setting"] == "raw") & (ps["method"] == "rank")].iloc[0]
    l1_med = float(l1_row["median"])
    l1_mean = float(l1_row["mean"])
    l1_hits = int(l1_row["hits"])
    l1_pass = bool(l1_med <= 0.10 and l1_hits >= 60)

    if not l1_pass:
        decision = "LOCATION-BREAK"
    elif s1_pass and s2_pass:
        decision = "CRITERIA MET"
    elif s1_pass and not s2_pass:
        decision = "POPULATION-ONLY"
    else:
        decision = "NULL"

    # Extra helpful summary rows for report
    def row_summary(arm, mode, method, d=32):
        sub = lu[(lu["arm"] == arm) & (lu["mode"] == mode) & (lu["d"] == d) & (lu["method"] == method)].sort_values("u")
        gain = np.log(2.0) - sub["nll"].values
        return dict(
            nll=boot_mean_ci(sub["nll"].values),
            acc=boot_mean_ci(sub["acc"].values),
            gain_over_const=boot_mean_ci(gain),
        )

    h_sep_raw = ps[(ps["arm"] == "H") & (ps["mode"] == "pure") & (ps["setting"] == "raw") & (ps["method"] == "sep")].iloc[0]
    h_sep_cal = ps[(ps["arm"] == "H") & (ps["mode"] == "pure") & (ps["setting"] == "cal") & (ps["method"] == "sep")].iloc[0]

    return dict(
        tag=tag,
        S1=dict(
            pass_=s1_pass,
            pop_S_d32_acc=s1_acc_ci,
            pop_S_d32_nll=s1_nll_ci,
            threshold=0.60,
        ),
        S2=dict(
            pass_=s2_pass,
            nll_gain_residual_global_over_pop=s2_delta_ci,
            residual_global_S_d32_nll=boot_mean_ci(res_g["nll"].values),
            residual_global_S_d32_acc=boot_mean_ci(res_g["acc"].values),
        ),
        L1=dict(
            pass_=l1_pass,
            median_rel_error=l1_med,
            mean_rel_error=l1_mean,
            exact_hits=l1_hits,
            total_users=128,
            peaks_detected=int(l1_row["peaks"]),
            thresholds=dict(max_median_error=0.10, min_exact_hits=60),
        ),
        decision=decision,
        extra=dict(
            H_pop_d32=row_summary("H", "pure", "population", 32),
            H_pure_global_d32=row_summary("H", "pure", "global", 32),
            H_res_global_d32=row_summary("H", "residual", "global", 32),
            S_pop_d32=row_summary("S", "pure", "population", 32),
            S_pure_global_d32=row_summary("S", "pure", "global", 32),
            S_res_global_d32=row_summary("S", "residual", "global", 32),
            H_pure_sep_raw=dict(median=float(h_sep_raw["median"]), mean=float(h_sep_raw["mean"]), hits=int(h_sep_raw["hits"])),
            H_pure_sep_cal=dict(median=float(h_sep_cal["median"]), mean=float(h_sep_cal["mean"]), hits=int(h_sep_cal["hits"])),
            dev_lock=obj(RESULTS / f"dev_lock_{tag}.json"),
        ),
    )


def build_tab_prismhard(tags):
    # Use the column layout of Table 12 for the reward-model features.
    dfs = []
    for t in tags:
        dfs.append(pd.read_csv(RESULTS / f"peak_summary_{t}.csv", dtype={"tag": str}))
    peak = pd.concat(dfs, ignore_index=True)

    methods = ["rank", "stable", "old", "pair", "node", "sep"]
    labels = ["Graph rank", "Stable Fisher", "Original Fisher", "Pairs", "Nodes", "Separability"]
    tag_labels = {"rmq": "Qwen3-1.7B RM (rmq)", "rml": "Llama-3.1-8B RM (rml)"}

    def one(tag, arm, mode, setting, m):
        sub = peak[(peak["tag"] == tag) & (peak["arm"] == arm) & (peak["mode"] == mode) & (peak["setting"] == setting) & (peak["method"] == m)]
        assert len(sub) == 1, (tag, arm, mode, setting, m)
        return sub.iloc[0]

    def med(tag, arm, mode, setting, m):
        if m == "sep" and arm == "S":
            return "--"
        return f"{100 * one(tag, arm, mode, setting, m)['median']:.1f}"

    cols = [(a, t, k) for a in ["H", "S"] for t in tags for k in ["pure", "residual"]]
    ncols = len(cols)
    colspec = "l" + "r" * ncols
    span_arm = 2 * len(tags)

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{PRISM forecasts on reward-model features for pure personal heads and personal adjustments to fixed population offsets. Entries give median relative error (\%) over all 128 held-out users per cell. Columns H and S are single-choice and rating targets. Each method is calibrated independently on 32 development users.}",
        r"\label{tab:prismhard_rm}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\toprule",
        rf"& \multicolumn{{{span_arm}}}{{c}}{{H: single choice}} & \multicolumn{{{span_arm}}}{{c}}{{S: ratings}} \\",
        "& " + " & ".join([rf"\multicolumn{{2}}{{c}}{{{tag_labels.get(t, t)}}}" for _ in ["H", "S"] for t in tags]) + r" \\",
        "& " + " & ".join(["Pure", "Residual"] * (2 * len(tags))) + r" \\",
        r"\midrule",
        " & ".join(["Users with peak"] + [str(int(one(t, a, k, "raw", "rank")["peaks"])) for a, t, k in cols]) + r" \\",
    ]
    for setting, title in [("raw", "Unscaled"), ("cal", "Development-rescaled")]:
        tex.extend([r"\midrule", rf"\multicolumn{{{ncols+1}}}{{l}}{{\emph{{{title}}}}}\\ "])
        for m, label in zip(methods, labels):
            tex.append(" & ".join([label] + [med(t, a, k, setting, m) for a, t, k in cols]) + r" \\")
    tex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (R / "table_prismhard.tex").write_text("\n".join(tex) + "\n", encoding="utf8")

    # Markdown version
    hdr = ["Method"] + [f"{a}/{t}/{k}" for a, t, k in cols]
    md_rows = [
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(["---"] * len(hdr)) + " |",
        "| Users with peak | " + " | ".join([str(int(one(t, a, k, "raw", "rank")["peaks"])) for a, t, k in cols]) + " |",
    ]
    for setting, title in [("raw", "Unscaled"), ("cal", "Development-rescaled")]:
        md_rows.append(f"| **{title}** | " + " | ".join([""] * len(cols)) + " |")
        for m, label in zip(methods, labels):
            md_rows.append("| " + " | ".join([label] + [med(t, a, k, setting, m) for a, t, k in cols]) + " |")
    (R / "table_prismhard.md").write_text("\n".join(md_rows) + "\n", encoding="utf8")


def main(tags):
    zs = {t: zeroshot_diagnostic(t) for t in tags}
    put(R / "zeroshot_rm_diagnostic.json", dict(utc=now(), models=zs))

    crit = {t: evaluate_criteria(t) for t in tags}
    put(R / "decision_criteria.json", dict(utc=now(), primary_tag=tags[0], criteria=crit))

    build_tab_prismhard(tags)
    print(json.dumps({"zeroshot": zs, "decisions": {t: {k: crit[t][k] for k in ("S1", "S2", "L1", "decision")} for t in tags}}, indent=2), flush=True)


if __name__ == "__main__":
    tags = sys.argv[1:] or ["rmq", "rml"]
    main(tags)
