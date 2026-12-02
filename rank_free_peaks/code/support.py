import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path


WS = Path(__file__).resolve().parents[1]
PAPER = WS.parent
OUT = WS / "results"
LABEL = "additional"


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(name, result):
    path = OUT / name
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    path = OUT / name
    tmp = path.with_suffix(".part")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(tmp, "wt", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["analysis", *rows[0]])
        writer.writeheader()
        for row in rows:
            writer.writerow({"analysis": LABEL, **row})
    tmp.replace(path)
