"""Summarize and verify results for each reward model."""
import csv
import gzip
import sys
from collections import defaultdict
import numpy as np
from common import D, R, obj, put, now
from heads import GRID, PROTOCOLS, MODES, edges
from summarize import summary, interval


def run_summarize(tags):
    result = {tag: summary(tag) for tag in tags}
    result["tags"] = tags
    result["utc"] = now()
    put(R / "decision.json", result)
    print("Summarized", tags, now(), flush=True)
    return result


def run_verify(tags):
    dec = obj(R / "decision.json")
    testcounts = []
    for tag in tags:
        rec = {(x["u"], x["protocol"], x["mode"]): x for x in obj(R / f"predictions_{tag}.json")}
        audit = {}
        with gzip.open(R / f"curves_{tag}.csv.gz", "rt") as f:
            for x in csv.DictReader(f):
                uq = (x["u"], x["protocol"], x["mode"])
                audit.setdefault(uq, []).append((int(x["d"]), float(x["nll"]), float(x["accuracy"])))
        assert audit.keys() == rec.keys(), f"key mismatch for {tag}"
        errs = defaultdict(list)
        for uq, rows in audit.items():
            dims, loss, acc = map(np.asarray, zip(*rows))
            assert np.array_equal(dims, GRID) and np.all(np.isfinite(loss)) and (loss >= 0).all() and ((acc >= 0) & (acc <= 1)).all()
            i = int(np.argmax(loss))
            obs = None
            if 0 < i < len(dims) - 1:
                l = min(i - 1, min(range(len(dims)), key=lambda j: abs(dims[j] - 0.7 * dims[i])))
                r = max(i + 1, min(range(len(dims)), key=lambda j: abs(dims[j] - 1.4 * dims[i])))
                if loss[i] >= 0.02 + loss[l] and loss[i] >= 0.02 + loss[r]:
                    obs = dims[i]
            x = rec[uq]
            pred = x["proposed"]
            errs[uq[1:]].append((1.0 if obs is None or pred is None else abs(obs - pred) / obs, obs is not None))
        for x in dec[tag]["peak"]:
            if not x["users"]:
                continue
            data = errs[x["protocol"], x["mode"]]
            assert abs(x["errors"]["proposed"][0] - np.median([v[0] for v in data])) < 1e-10
            assert x["peak_count"] == sum(v[1] for v in data)
        testcounts.append(len(audit))
    put(
        R / "verification.json",
        dict(
            utc=now(),
            tags=tags,
            passed=True,
            curve_count=testcounts,
            dimensions=len(GRID),
            user_rows_seen=sum(testcounts) * len(GRID),
        ),
    )
    print("Verified", tags, testcounts, flush=True)


def run_details(tags):
    users = obj(R / "users.json")
    out = {"split": {}, "model": {}}
    tr = obj(D / "train.json")
    for name in ("dev", "blind"):
        sample = [x for x in users if x["group"] == name]
        rpt = [len(edges(tr[x["u"]], "A", 1.0)[0]) for x in sample]
        out["split"][name] = {k: sum(x[k] for x in sample) for k in ("train_convs", "test_convs", "train_turns", "test_turns")}
        out["split"][name].update(
            any_aggregate_users=sum(x > 0 for x in rpt),
            eligible_aggregate_users=sum(x >= 2 for x in rpt),
            repeat_edges=sum(rpt),
        )
    for tag in tags:
        item = {}
        pred = obj(R / f"predictions_{tag}.json")
        obs = obj(R / f"outcomes_{tag}.json")
        hh = [x for x in pred if x["mode"] == "pure" and x["protocol"] == "H"]
        item["training_graph"] = {k: np.quantile([x[k] for x in hh], [0, 0.25, 0.5, 0.75, 1]).tolist() for k in ["q", "m", "n", "proposed"]}
        audit = obj(R / f"eval_audit_{tag}.json")
        item["max_grad"] = audit["max_grad"]
        item["heldout_pairs"] = sum(x["m"] for x in audit["users"])
        item["offset_effect"] = {}
        for p in PROTOCOLS:
            tab = {(v["u"], v["mode"]): v for v in obs if v["protocol"] == p}
            ids = sorted({x[0] for x in tab})
            if not ids:
                continue
            ix = np.random.default_rng(81031).integers(len(ids), size=(5000, len(ids)))
            item["offset_effect"][p] = {
                k: interval(np.mean, [tab[u, "residual"][k] - tab[u, "pure"][k] for u in ids], ix)
                for k in ("nll32", "acc32")
            }
        out["model"][tag] = item
    put(R / "details.json", out)
    print("Details saved for", tags, flush=True)


if __name__ == "__main__":
    tags = sys.argv[1:] or ["rmq", "rml"]
    run_summarize(tags)
    run_verify(tags)
    run_details(tags)
