"""Index the original corpus in deterministic prompt-hash order."""
import hashlib
import json
from pathlib import Path
import unicodedata


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC",text).split())


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index():
    found = {}
    total = 0
    for path in sorted(Path("data/ultrafeedback").glob("*.jsonl")):
        with path.open("rb") as reader:
            while True:
                pos = reader.tell()
                line = reader.readline()
                if not line:
                    break
                obj = json.loads(line)
                key = normalize(obj["instruction"])
                total += 1
                if key:
                    found.setdefault(digest(key), (str(path),pos))
    rows = sorted((k,*v) for k,v in found.items())
    assert len(rows) >= 384
    Path("results/corpus.json").write_text(json.dumps(dict(rows=total,unique=len(rows),
        order_sha256=digest("\n".join(row[0] for row in rows))),indent=2))
    Path("data/pool_index.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    index()

