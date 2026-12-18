"""Download Skywork-Reward-V2 models from ModelScope (fallback hf-mirror) and verify sha256 against hf-mirror LFS metadata."""
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

MODELS_DIR = Path("models")
HF_MIRROR = "https://hf-mirror.com"
MODELSCOPE = "https://www.modelscope.cn/models"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_hf_tree(repo_id: str):
    url = f"{HF_MIRROR}/api/models/{repo_id}/tree/main"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    cmd = [
        "curl", "-fSL", "--retry", "5", "--retry-delay", "3",
        "-C", "-", "-o", str(tmp), url,
    ]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"curl failed ({res.returncode}) for {url}")
    tmp.replace(dest)


def download_repo(repo_id: str):
    local_dir = MODELS_DIR / repo_id.replace("/", "--")
    local_dir.mkdir(parents=True, exist_ok=True)
    tree = fetch_hf_tree(repo_id)
    verified = {}
    for entry in tree:
        if entry.get("type") != "file":
            continue
        rel = entry["path"]
        if rel.startswith(".") or rel.endswith(".png") or rel.endswith(".jpg") or rel == "README.md":
            continue
        dest = local_dir / rel
        expected_sha = entry.get("lfs", {}).get("oid")
        expected_size = entry.get("size")
        if dest.exists():
            if expected_sha:
                got = sha256_file(dest)
                if got == expected_sha:
                    print(f"[SKIP verified] {repo_id}/{rel}", flush=True)
                    verified[rel] = got
                    continue
                else:
                    print(f"[RE-DOWNLOAD sha mismatch] {repo_id}/{rel}", flush=True)
                    dest.unlink()
            elif expected_size is not None and dest.stat().st_size == expected_size:
                print(f"[SKIP size ok] {repo_id}/{rel}", flush=True)
                verified[rel] = sha256_file(dest)
                continue

        ms_url = f"{MODELSCOPE}/{repo_id}/resolve/master/{rel}"
        hf_url = f"{HF_MIRROR}/{repo_id}/resolve/main/{rel}"
        print(f"[DOWNLOAD] {repo_id}/{rel} ({(expected_size or 0)/1e6:.1f} MB) via ModelScope...", flush=True)
        try:
            download_file(ms_url, dest)
        except Exception as e:
            print(f"  ModelScope failed ({e}), falling back to hf-mirror...", flush=True)
            download_file(hf_url, dest)

        got = sha256_file(dest)
        if expected_sha:
            if got != expected_sha:
                dest.unlink(missing_ok=True)
                raise ValueError(f"SHA256 mismatch for {repo_id}/{rel}: got {got}, expected {expected_sha}")
            print(f"  [VERIFIED sha256] {rel}: {got[:16]}...", flush=True)
        else:
            print(f"  [OK] {rel}: {got[:16]}...", flush=True)
        verified[rel] = got

    manifest_path = local_dir / "_verified_manifest.json"
    manifest_path.write_text(json.dumps({"repo_id": repo_id, "files": verified}, indent=2) + "\n")
    print(f"[DONE] {repo_id} -> {local_dir} ({len(verified)} files)", flush=True)


if __name__ == "__main__":
    repos = sys.argv[1:] or [
        "Skywork/Skywork-Reward-V2-Qwen3-1.7B",
        "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
    ]
    for r in repos:
        download_repo(r)
