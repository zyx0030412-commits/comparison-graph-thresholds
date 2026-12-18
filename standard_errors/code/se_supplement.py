"""Standard errors computed from result files in this package (run from the package root).

Ridge of Proposition 18 (Table 5): 2,000 resamples of the eight training sets, as in
benchmark_inference/code/summarize.py. PRISM learning gains: 5,000 resamples of users, as in
prism_rm/code/learning.py. Hill exponents: 2,000 resamples of projections, as in mechanism/code/summarize.py.
Peak frequency under randomized choices: binomial standard error.
"""
import numpy as np, pandas as pd

rows = []
e = pd.read_csv("benchmark_inference/results/e_instances.csv")
ids = np.random.default_rng(51005).integers(8, size=(2000, 8))
for (prot, tau), g in e[(e.split == "new_prompt") & (e.method == "cal-global")].groupby(["protocol", "tau"]):
    v = g.groupby("block").delta.mean().values
    rows.append(dict(study="ridge_bound", key=f"{prot} tau={tau}", estimate=v.mean(), se=v[ids].mean(1).std(ddof=1)))

def user_se(x):
    x = np.asarray(x); i = np.random.default_rng(81031).integers(len(x), size=(5000, len(x)))
    return x[i].mean(1).std(ddof=1)
for path, col, feat in [("prism_fisher/results/learning_users.csv.gz", "condition", "LM 0.5B"),
                        ("prism_rm/results/learning_users_rmq.csv.gz", "arm", "RM 1.7B"),
                        ("prism_rm/results/learning_users_rml.csv.gz", "arm", "RM 8B")]:
    u = pd.read_csv(path); u = u[u.d == 32]
    for (target, mode), g in u.groupby([col, "mode"]):
        w = g.pivot_table(index="u", columns="method", values="nll")
        for ref in ("constant", "population"):
            v = (w[ref] - w["global"]).dropna()  # positive: the tuned personal head is better
            rows.append(dict(study="prism_learning", key=f"{feat} {'choices' if target == 'H' else 'ratings'} {mode} vs {ref}",
                             estimate=v.mean(), se=user_se(v)))

def hills(values, k):
    return k / np.log(values[..., -k:] / values[..., -k - 1, None]).sum(axis=-1)
c = pd.read_csv("mechanism/results/C.csv.gz")
for fam, x in c.groupby("family", sort=False):
    q = int(x.q.iloc[0]); n = x.projection_seed.nunique()
    draws = np.random.default_rng(41041).integers(n, size=(2000, n))
    for d, y in x.groupby("d"):
        vals = y.sort_values("projection_seed")["null_loss"].to_numpy()
        rows.append(dict(study="hill_k32", key=f"{fam} d-q={d - q}", estimate=hills(np.sort(vals), 32),
                         se=hills(np.sort(vals[draws], axis=-1), 32).std(ddof=1)))

k, n = 635, 640
rows.append(dict(study="randomized_choices", key="peaks 635/640", estimate=k / n, se=np.sqrt(k / n * (1 - k / n) / n)))
pd.DataFrame(rows).to_csv("standard_errors/results/supplement_se.csv", index=False)
print(pd.DataFrame(rows).to_string())
