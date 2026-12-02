"""Tables 7–11 from individual, projection and design records."""
import sys
import numpy as np
import pandas as pd
from records import ROOT, frame, document, print_tables

def prism_tables():
    errors = frame("prism_fisher", "peak_errors.csv.gz")
    present = errors.forecast.notna() & errors.peak.notna()
    errors["recomputed"] = 1.0
    errors.loc[present, "recomputed"] = abs(errors.loc[present, "forecast"] - errors.loc[present, "peak"]) / errors.loc[present, "peak"]
    np.testing.assert_allclose(errors.recomputed, errors.error)
    grouped = errors.groupby(["condition", "tag", "mode", "method", "setting"])
    assert grouped.u.nunique().eq(128).all() and grouped.size().eq(128).all()
    med = 100 * grouped.recomputed.median()
    counts = grouped.peak.count()
    cols = [(c,t,m) for c in ("S","H") for t in ("05","15") for m in ("pure","residual")]
    def cell(key, method, setting, places):
        if key[0] == "S" and method == "sep":
            return "--"
        return f"{med[(*key, method, setting)]:.{places}f}"
    methods = [("Graph rank","rank"),("Fisher, first maximum","stable"),("Fisher, floating-point maximum","old"),
               ("Pairs","pair"),("Nodes","node"),("Separability","sep")]
    main = []
    for name, method in methods:
        if method == "old":
            continue
        row = [name]
        for condition in ("S","H"):
            for tag in ("05","15"):
                key = condition, tag, "pure"
                row.append("--" if condition == "S" and method == "sep" else " / ".join(cell(key, method, setting, 0) for setting in ("raw","cal")))
        main.append(row)
    full = [["Users with peak", *[str(counts[(*k,"rank","raw")]) for k in cols]]]
    for setting in ("raw","cal"):
        for name, method in methods:
            full.append([setting+" "+name, *[cell(k,method,setting,1) for k in cols]])
    return {8:(["Forecast"]+[" ".join(k) for k in cols],full)}

def census():
    groups = []
    for key, part in [("prism","score all-pairs"),("multi","pooled individual votes")]:
        f = frame("graph_census","participants_"+key+".csv")
        groups.append(f.loc[f.condition.str.contains(part), "q"])
    assert [len(g) for g in groups] == [1396,227]
    rows = []
    for width in (8,16,32,64):
        row = [str(width)]
        for ranks in groups:
            count = ranks.between(width/2,2*width).sum()
            row.append(f"{count} ({100*count/len(ranks):.1f}%)")
        rows.append(row)
    return ["Width","PRISM","MultiPref"], rows

def choices():
    records = frame("measured_widths", "measurements.csv").query("dataset == 'prism'")
    rows = []
    for method in ("iso","conditional","pairs_cal","nodes_cal","const","log"):
        row = [method]
        for target in ("t","peak"):
            for tag in ("05","15"):
                g = records[records.tag == tag]
                assert len(g) == 256
                pred = g[method+"_"+target]
                obs = g.t_obs if target == "t" else g.p_main
                if target == "peak":
                    pred = pred.groupby(g.unit).median()
                    obs = obs.groupby(g.unit).first()
                error = (abs(pred-obs)/obs).fillna(1)
                row.append(f"{100*error.median():.1f}")
        rows.append(row)
    for col, label in [("p_lo","1e-6"),("p_main","1e-4"),("p_hi","1e-2")]:
        row = ["Measured T, "+label,"--","--"]
        for tag in ("05","15"):
            g = records[records.tag == tag]
            row.append(f"{100*((g.t_obs-g[col]).abs()/g[col]).fillna(1).median():.1f}")
        rows.append(row)
    return ["Forecast","Width 0.5B","Width 1.5B","Peak 0.5B","Peak 1.5B"],rows

def multipref():
    records = pd.concat([frame("multipref_designs", f"predictions_{part}.csv") for part in ("original","extension")])
    curves = frame("multipref_designs","curves.csv")
    rows = []
    for q in (16,18,20,22,24):
        obs, err = [], []
        for protocol, methods in [("soft",("rank","pairs","fisher")),("hard",("rank","separation","pairs"))]:
            mask = lambda f: (f.model == "05") & (f.q == q) & (f.protocol == protocol)
            c = curves[mask(curves)].sort_values("width")
            peak = c.loc[c.median_nll.idxmax(),"width"]
            obs.append(str(peak))
            g = records[mask(records)]
            assert len(g) == 36
            err.extend(f"{100*abs(g[m].median()-peak)/peak:.1f}" for m in methods)
        rows.append([str(q)," / ".join(obs),*err])
    full = []
    for protocol in ("soft","hard"):
        for tag in ("05","15"):
            c = frame("multipref","curves.csv").query("target == 'human' and protocol == @protocol and model == @tag")
            forecasts = pd.DataFrame(document("multipref",f"forecasts_{tag}.json"))
            observed, errors = [], []
            for family in ("low","high"):
                g = c[c.family==family].sort_values("d")
                peak = g.loc[g["median"].idxmax(),"d"]
                observed.append(str(peak))
                ff = forecasts[(forecasts.family==family)&(forecasts.protocol==protocol)]
                assert len(ff)==36
                errors.append([abs(ff[m].median()-peak)/peak if ff[m].count()>18 else 1.
                               for m in ("rank","cone","pairs","nodes","connectivity","han")])
            full.append([tag+" "+protocol,", ".join(observed),*[f"{100*v:.1f}" for v in np.mean(errors,axis=0)]])
    return {10:(["Rank","Peaks","Soft rank","Pairs","Fisher","Single rank","Width","Pairs"],rows),
            11:(["Model and targets","Peaks","Rank","Width","Pairs","Nodes","Connectivity","Fisher"],full)}

def tables():
    return prism_tables() | {7:census(),9:choices()} | multipref()

if __name__ == "__main__":
    print_tables(tables())
