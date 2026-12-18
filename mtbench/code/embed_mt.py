"""Frozen fp32 response features for MT-Bench nodes, same protocol as prism/code/embed.py.

Prompt: chat template of the conversation up to the judged turn (turn 1: first user
message; turn 2: user, assistant turn 1, user), add_generation_prompt, last 256 tokens.
Response: first 128 tokens of the judged assistant turn. Feature: mean of the last hidden
state over response tokens (reference.forward_rows). Usage: python embed_mt.py 05|15
"""
import json, os, sys, time, hashlib
from pathlib import Path
from types import MethodType
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from reference import row_linear, forward_rows

W = Path(__file__).resolve().parents[1]
M = Path(os.environ.get('MODEL_DIR', W / 'models'))
SRC = {'05': M/'Qwen--Qwen2.5-0.5B-Instruct',
       '15': M/'Qwen--Qwen2.5-1.5B-Instruct/989aa7980e4cf806f80c7fef2b1adb7bc71aa306'}
SHA = {'05': 'fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe',
       '15': 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def main(tag):
    src = SRC[tag]
    assert sha(src/'model.safetensors') == SHA[tag]
    nodes = json.loads((W/'data/nodes.json').read_text(encoding='utf8'))
    tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    inputs = []
    for nd in nodes:
        msgs = [{'role': r, 'content': c} for r, c in nd['history']]
        p = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)[-256:]
        c = tok.encode(nd['response'], add_special_tokens=False)[:128]
        if not c:
            c = [tok.eos_token_id]  # empty response: score the end-of-turn token only
        inputs.append((list(p), c))
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=torch.float32, attn_implementation='eager',
                                                 local_files_only=True).to('cuda').eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear):
            mod.forward = MethodType(row_linear, mod)
    X = np.empty((len(nodes), model.config.hidden_size), np.float32)
    lp = np.empty(len(nodes))
    start = time.monotonic()
    with torch.inference_mode():
        # turn-1 nodes of one question share the prompt: batch them in rows of 3
        groups = {}
        for i, (p, c) in enumerate(inputs):
            groups.setdefault(tuple(p), []).append(i)
        for p, rows in groups.items():
            for st in range(0, len(rows), 3):
                ids = rows[st:st+3]
                a, b = forward_rows(model, list(p), [inputs[i][1] for i in ids], tok.pad_token_id)
                lp[ids] = a.cpu().numpy(); X[ids] = b.cpu().numpy()
        # parity: single-row recomputation of 12 nodes must match the batched rows
        diffs = []
        for i in range(0, len(nodes), 80):
            a, b = forward_rows(model, inputs[i][0], [inputs[i][1]], tok.pad_token_id)
            diffs.append(float(np.max(abs(b.cpu().numpy()[0]-X[i]))))
    assert np.isfinite(X).all() and max(diffs) <= 1e-5, diffs
    np.savez(W/f'data/features_{tag}.npz', X=X, lp=lp)
    meta = dict(tag=tag, nodes=len(X), hidden=X.shape[1], parity_max=max(diffs), seconds=time.monotonic()-start,
                truncated_prompts=sum(len(tok.apply_chat_template([{'role': r, 'content': c} for r, c in nd['history']],
                                                                  tokenize=True, add_generation_prompt=True)) > 256 for nd in nodes),
                truncated_responses=sum(len(tok.encode(nd['response'], add_special_tokens=False)) > 128 for nd in nodes),
                empty_responses=sum(not nd['response'].strip() for nd in nodes))
    (W/f'results/features_{tag}.json').write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
