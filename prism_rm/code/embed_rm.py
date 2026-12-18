"""Reward-model feature extraction (bf16) + 200-node score-head linear recomputation sanity check."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import D, R, obj, put, digest, now

MODEL_MAP = {
    "rmq": (
        "Skywork/Skywork-Reward-V2-Qwen3-1.7B",
        Path("models/Skywork--Skywork-Reward-V2-Qwen3-1.7B"),
    ),
    "rml": (
        "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        Path("models/Skywork--Skywork-Reward-V2-Llama-3.1-8B"),
    ),
}


def build_input_ids(tok, texts, max_hist_tokens=256, max_resp_tokens=128):
    """Format each (hist, resp) with the RM's own chat template and match embed.py truncation."""
    is_qwen3 = "qwen3" in (tok.name_or_path or "").lower()
    hist_cache = {}
    all_ids = []
    n_hist_trunc = 0
    n_resp_trunc = 0
    n_prefix_mismatch = 0

    def strip_dup_bos(s: str) -> str:
        if tok.bos_token is not None and s.startswith(tok.bos_token):
            return s[len(tok.bos_token):]
        return s

    for _, h, resp in texts:
        hist_key = tuple(map(tuple, h))
        if hist_key not in hist_cache:
            msgs = [{"role": r, "content": c} for r, c in hist_key]
            # For Qwen3, apply_chat_template on full conversation appends <think>\n\n</think>\n\n
            # before the last assistant response, which corresponds to enable_thinking=False
            # on add_generation_prompt=True.
            kwargs = {"tokenize": False, "add_generation_prompt": True}
            if is_qwen3:
                kwargs["enable_thinking"] = False
            h_str = strip_dup_bos(tok.apply_chat_template(msgs, **kwargs))
            h_ids = tok.encode(h_str, add_special_tokens=True)
            hist_cache[hist_key] = (msgs, h_str, h_ids)

        msgs, h_str, h_ids = hist_cache[hist_key]

        # Truncate response to first 128 tokens (matching embed.py)
        resp_toks = tok.encode(resp, add_special_tokens=False)
        if len(resp_toks) > max_resp_tokens:
            n_resp_trunc += 1
            resp_trunc = tok.decode(resp_toks[:max_resp_tokens], skip_special_tokens=False)
        else:
            resp_trunc = resp

        full_msgs = msgs + [{"role": "assistant", "content": resp_trunc}]
        full_str = strip_dup_bos(tok.apply_chat_template(full_msgs, tokenize=False))

        if len(h_ids) <= max_hist_tokens:
            seq = tok.encode(full_str, add_special_tokens=True)
        else:
            n_hist_trunc += 1
            if full_str.startswith(h_str):
                tail_str = full_str[len(h_str):]
                tail_ids = tok.encode(tail_str, add_special_tokens=False)
                # Keep BOS token (if present) + last (max_hist_tokens - 1) tokens of history,
                # or exact last max_hist_tokens if no BOS token.
                if tok.bos_token_id is not None and h_ids[0] == tok.bos_token_id:
                    h_keep = [tok.bos_token_id] + h_ids[-(max_hist_tokens - 1):]
                else:
                    h_keep = h_ids[-max_hist_tokens:]
                seq = h_keep + tail_ids
            else:
                n_prefix_mismatch += 1
                full_ids = tok.encode(full_str, add_special_tokens=True)
                # Fallback: keep last max_hist_tokens + tail from the end of full_ids
                tail_len = max(1, len(full_ids) - len(h_ids))
                keep_total = max_hist_tokens + tail_len
                if tok.bos_token_id is not None and full_ids[0] == tok.bos_token_id:
                    seq = [tok.bos_token_id] + full_ids[-(keep_total - 1):]
                else:
                    seq = full_ids[-keep_total:]

        assert len(seq) > 0
        all_ids.append(seq)

    stats = dict(
        n_nodes=len(all_ids),
        n_hist_truncated=n_hist_trunc,
        n_resp_truncated=n_resp_trunc,
        n_prefix_mismatch=n_prefix_mismatch,
        min_len=int(min(len(x) for x in all_ids)),
        med_len=float(np.median([len(x) for x in all_ids])),
        max_len=int(max(len(x) for x in all_ids)),
    )
    return all_ids, stats


def main(tag: str, batch_size: int = 16):
    assert tag in MODEL_MAP, f"Unknown tag {tag}"
    repo_id, local_dir = MODEL_MAP[tag]
    assert local_dir.exists(), f"Missing local model dir {local_dir}"

    texts = obj(D / "texts.json")
    assert len(texts) == 7743, f"Expected 7743 texts, got {len(texts)}"
    lp = np.load(D / "features_05.npz")["lp"].copy()
    assert lp.shape == (7743,) and np.isfinite(lp).all()

    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    assert tok.pad_token_id is not None, "Tokenizer has no pad_token_id"
    pad_id = tok.pad_token_id

    all_ids, tok_stats = build_input_ids(tok, texts, max_hist_tokens=256, max_resp_tokens=128)
    print(f"[{tag}] tokenization stats:", json.dumps(tok_stats), flush=True)

    # Sort by length for minimal padding waste while restoring exact original node order
    order = np.argsort([len(x) for x in all_ids])

    free_gb, total_gb = [x / 1e9 for x in torch.cuda.mem_get_info(0)]
    dev_name = torch.cuda.get_device_name(0)
    print(f"[{tag}] GPU 0: {dev_name}, free={free_gb:.2f}GB / total={total_gb:.2f}GB", flush=True)

    t0 = time.monotonic()
    t_utc0 = now()
    with torch.inference_mode():
        model = AutoModelForSequenceClassification.from_pretrained(
            local_dir,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            num_labels=1,
        ).to("cuda:0").eval()
        model.config.pad_token_id = pad_id

        H = int(model.config.hidden_size)
        N = len(all_ids)
        X = np.empty((N, H), dtype=np.float32)
        scores = np.empty(N, dtype=np.float32)

        done = 0
        for st in range(0, N, batch_size):
            batch_idx = order[st:st + batch_size]
            seqs = [all_ids[i] for i in batch_idx]
            lens = [len(s) for s in seqs]
            max_l = max(lens)
            input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device="cuda:0")
            attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device="cuda:0")
            for b, (s, l) in enumerate(zip(seqs, lens)):
                input_ids[b, :l] = torch.tensor(s, dtype=torch.long, device="cuda:0")
                attn_mask[b, :l] = 1
                assert pad_id not in s, f"Real token equals pad_token_id in node {batch_idx[b]}"

            out = model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            last_h = out.hidden_states[-1]  # [B, L, H] in bf16
            last_pos = torch.tensor([l - 1 for l in lens], dtype=torch.long, device="cuda:0")
            b_arange = torch.arange(len(seqs), device="cuda:0")
            pooled_h = last_h[b_arange, last_pos]  # [B, H]
            logits = out.logits.squeeze(-1)  # [B]

            X[batch_idx] = pooled_h.float().cpu().numpy()
            scores[batch_idx] = logits.float().cpu().numpy()

            done += len(seqs)
            if done % 1024 < len(seqs) or done == N:
                print(f"[{tag}] {done}/{N} elapsed={time.monotonic()-t0:.1f}s", flush=True)

        # Extract score head weights for 200-node sanity check
        score_w_bf16 = model.score.weight.detach().cpu()  # [1, H] bf16
        score_b_bf16 = (
            model.score.bias.detach().cpu()
            if getattr(model.score, "bias", None) is not None
            else None
        )
        score_w = score_w_bf16.float().numpy()  # [1, H]
        score_b = (
            score_b_bf16.float().numpy()
            if score_b_bf16 is not None
            else np.zeros(1, dtype=np.float32)
        )

    elapsed = time.monotonic() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated(0) / 1e9

    assert X.shape == (7743, H) and np.isfinite(X).all()
    assert scores.shape == (7743,) and np.isfinite(scores).all()
    assert lp.shape == (7743,) and np.isfinite(lp).all()

    # Sanity check: 200 random nodes recompute scalar reward from X with RM score head (bf16 linear + fp32 check)
    rng = np.random.default_rng(52001)
    idx200 = rng.choice(N, size=200, replace=False)
    x200_bf16 = torch.from_numpy(X[idx200]).to(torch.bfloat16)
    recomp_bf16 = torch.nn.functional.linear(x200_bf16, score_w_bf16, score_b_bf16).squeeze(-1).float().numpy()
    diffs_bf16 = np.abs(recomp_bf16 - scores[idx200])
    max_diff_bf16 = float(diffs_bf16.max())
    mean_diff_bf16 = float(diffs_bf16.mean())

    recomp_f32 = (X[idx200] @ score_w.T).squeeze(-1) + score_b[0]
    diffs_f32 = np.abs(recomp_f32 - scores[idx200])
    max_diff_f32 = float(diffs_f32.max())
    max_rel_f32 = float(np.max(diffs_f32 / np.maximum(np.abs(scores[idx200]), 1.0)))

    passed = bool(max_diff_bf16 <= 1e-2 and max_rel_f32 <= 1e-2)
    print(
        f"[{tag}] 200-node score-head sanity check: bf16_max_abs={max_diff_bf16:.6e}, "
        f"f32_max_abs={max_diff_f32:.6e}, f32_max_rel={max_rel_f32:.6e}, passed={passed}",
        flush=True,
    )
    assert passed, f"Score head pooling sanity check FAILED: bf16_max={max_diff_bf16}, f32_rel={max_rel_f32}"

    # Also verify full 7,743 nodes in bf16
    all_recomp_bf16 = torch.nn.functional.linear(
        torch.from_numpy(X).to(torch.bfloat16), score_w_bf16, score_b_bf16
    ).squeeze(-1).float().numpy()
    all_max_diff_bf16 = float(np.abs(all_recomp_bf16 - scores).max())

    np.savez(D / f"features_{tag}.npz", X=X, lp=lp)
    np.save(D / f"rm_score_{tag}.npy", scores)

    parity_rec = dict(
        utc=now(),
        tag=tag,
        repo_id=repo_id,
        sanity_nodes=200,
        seed=52001,
        max_abs_diff_200_bf16=max_diff_bf16,
        mean_abs_diff_200_bf16=mean_diff_bf16,
        max_abs_diff_all_bf16=all_max_diff_bf16,
        max_abs_diff_200_f32=max_diff_f32,
        max_rel_diff_200_f32=max_rel_f32,
        tolerance=1e-2,
        score_min=float(scores.min()),
        score_median=float(np.median(scores)),
        score_max=float(scores.max()),
        score_std=float(scores.std()),
        passed=passed,
    )
    put(R / f"parity_{tag}.json", parity_rec)

    feat_rec = dict(
        utc=now(),
        tag=tag,
        repo_id=repo_id,
        nodes=int(X.shape[0]),
        hidden=int(X.shape[1]),
        dtype="float32_from_bfloat16",
        tok_stats=tok_stats,
        sha256=digest(D / f"features_{tag}.npz"),
        rm_score_sha256=digest(D / f"rm_score_{tag}.npy"),
    )
    put(R / f"features_{tag}.json", feat_rec)

    gpu_rec = dict(
        job=f"embeddings_{tag}",
        start_utc=t_utc0,
        end_utc=now(),
        seconds=round(elapsed, 3),
        gpu_hours=round(elapsed / 3600.0, 6),
        device=dev_name,
        gpu_index=0,
        peak_vram_gb=round(peak_vram_gb, 3),
    )
    with (R / "gpu_usage.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(gpu_rec) + "\n")

    print(f"[{tag}] DONE in {elapsed:.1f}s ({elapsed/3600:.4f} GPU-h), peak VRAM {peak_vram_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    tag = sys.argv[1]
    bs = int(sys.argv[2]) if len(sys.argv) > 2 else (32 if tag == "rmq" else 16)
    main(tag, bs)
