"""The first calibration prompt scored by the original BF16 implementation."""
from hashlib import sha256
import json
from pathlib import Path

NAME = "000_000082d2524c128cb6a50b377e2bacd12bddc28771f66638942c61897ab807bd.json"
SHA256 = "d9b6866feccee9ad3f95fd289ad870364301960acfb84ccba339c14ff972a92b"


def load_benchmark(folder=Path("results/benchmark_shard")):
    path = folder / NAME
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for calibration shard {path}")
    return json.loads(raw)
