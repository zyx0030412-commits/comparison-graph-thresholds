"""Record hashes of the inputs for each reward model."""
import sys
from common import D, R, obj, put, digest, now

def main(tags):
    files = [
        Path("prereg.md"),
        Path("deviations.md"),
        *sorted(Path("code").glob("*.py")),
        *sorted(Path("code").glob("*.sh")),
        *sorted(Path("code").glob("*.json")),
        *sorted(D.glob("*.json")),
    ]
    for tag in tags:
        files.append(D / f"features_{tag}.npz")
        files.append(D / f"rm_score_{tag}.npy")
    files += [R / "source_audit.json", R / "users.json"]
    for tag in tags:
        files += [R / f"{name}_{tag}.json" for name in ("actions", "predictions", "calibration", "sanity", "parity", "features")]
        assert obj(R / f"sanity_{tag}.json")["passed"], f"sanity failed for {tag}"
    assert not (R / "opening.json").exists(), "Already opened!"
    seal_path = R / "seal.json"
    if seal_path.exists():
        seal_path.unlink()
    seal_obj = dict(utc=now(), tags=tags, hashes={p.as_posix(): digest(p) for p in files})
    put(seal_path, seal_obj)
    h = digest(seal_path)
    # Save the hash of the input manifest.
    put(R / "local_receipt.json", dict(utc=now(), sha256=h, tags=tags))
    print("SEALED", tags, h, flush=True)

if __name__ == "__main__":
    from pathlib import Path
    tags = sys.argv[1:] or ["rmq", "rml"]
    main(tags)
