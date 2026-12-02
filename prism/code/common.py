"""prism paths, stable identifiers and atomic metadata."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data"
R = Path(__file__).resolve().parents[1] / "results"
def key(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()

def read(p):
    return Path(p).read_text(encoding="utf8")

def obj(p):
    return json.loads(read(p))

def put(p, obj_):
    p = Path(p)
    tmp = p.with_name(p.name+".tmp")
    tmp.write_text(json.dumps(obj_, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(p)

def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

