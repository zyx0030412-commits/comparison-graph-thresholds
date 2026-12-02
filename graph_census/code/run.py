"""Read one authenticated source and write text-free graph statistics."""
import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import platform
import time

from files import write_json
from graphs import RANKS, WIDTHS, regime
from sources import READERS, Reader

USER_FIELDS = ("condition", "user", "prompts", "m", "e", "V", "c", "q",
               "repeated_pairs", "simple_cycles", "multigraph_cycles", "forest",
               "multigraph_forest", "cyclic_prompts", "forest_prompts")


def save_participants(out, key, identities):
    if not identities:
        return
    columns = [f"d{d}" for d in RANKS + WIDTHS]
    with (out / f"participants_{key}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*USER_FIELDS, *columns])
        writer.writeheader()
        for condition, user, row in identities:
            writer.writerow(dict(condition=condition, user=user, **{
                k: row[k] for k in USER_FIELDS[2:]}, **{
                f"d{d}": regime(row["q"], d) for d in RANKS + WIDTHS}))
    header = ("condition", "user", "statistic", "value", "prompts")
    with gzip.open(out / f"user_structures_{key}.csv.gz", "wt", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for condition, user, row in identities:
            for k in ("structure", "prompt_m", "shapes"):
                writer.writerows((condition, user, k, value, n) for value, n in row[k].items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=READERS)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    out = args.root / "results"
    manifest_path = out / f"source_{args.key}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "complete", f"{args.key} is incomplete"
    started = datetime.now(timezone.utc).isoformat()
    t = time.monotonic()
    reader = Reader(args.root, manifest)
    conditions = READERS[args.key](reader)
    assert set(reader.counts) == set(reader.names())
    records = []
    identities = []
    for condition in conditions:
        record, participants = condition.finalize()
        assert record["m"] > 0, f"No valid comparison edges in {condition.name}"
        records.append(record)
        identities.extend((condition.name, user, row) for user, row in participants.items())
    save_participants(out, args.key, identities)
    result = dict(source=args.key, repo=manifest["repo"], revision=manifest["revision"],
                  rows_per_file=dict(reader.counts), parquet_expected_rows=reader.files_expected,
                  source_rows=sum(reader.counts.values()), conditions=records,
                  started_utc=started, ended_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.monotonic()-t, python=platform.python_version(),
                  platform=platform.system(), gpu_hours=0)
    write_json(out / f"stats_{args.key}.json", result)
    print(f"{args.key}: {len(records)} conditions completed", flush=True)


if __name__ == "__main__":
    main()

