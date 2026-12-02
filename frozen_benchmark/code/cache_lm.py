"""Generate and score frozen completions. One resumable prompt per cache shard."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from reference import load_model, score

from corpus import normalize, digest
from benchmark_input import load_benchmark
from gpu import measured_gpu

CACHE = Path("data/rollouts")


def encode(tok,text):
    ids = tok.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True)
    return ids[-256:]


def shard(model,reference,tok,seq,key,path,offset):
    with open(path,"rb") as f:
        f.seek(offset)
        native = json.loads(f.readline())
    instruction = normalize(native["instruction"])
    assert digest(instruction) == key
    prompt = encode(tok,instruction)
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos,int) else set(eos)
    pad = tok.pad_token_id
    passed, seen = [], set()
    attempts = empty = duplicates = 0
    torch.manual_seed((int(key[:16],16)+47119)%(2**63-1))
    input_ids = torch.tensor([prompt],device="cuda")
    with torch.inference_mode():
        while len(passed)<16 and attempts<64:
            batch = min(16-len(passed),64-attempts)
            gen = model.generate(input_ids=input_ids,attention_mask=torch.ones_like(input_ids),
                      num_return_sequences=batch,do_sample=True,temperature=.8,top_p=.95,top_k=0,
                      max_new_tokens=128,use_cache=True,pad_token_id=pad)
            for sample in gen[:,len(prompt):].tolist():
                attempts += 1
                end = next((j+1 for j,k in enumerate(sample) if k in eos),len(sample))
                completion = sample[:end]
                text = normalize(tok.decode(completion,skip_special_tokens=True))
                if not text:
                    empty += 1
                elif text in seen:
                    duplicates += 1
                else:
                    seen.add(text)
                    passed.append(completion)
        meta = dict(hash=key,attempts=attempts,empty=empty,duplicates=duplicates)
        if len(passed)<16:
            (CACHE/(key+".reject")).write_text(json.dumps(meta))
            return False
    meta.update(index=seq,prompt=prompt,completions=passed,native=native)
    save_scored(reference,tok,meta)
    return True


@torch.inference_mode()
def save_scored(reference,tok,item):
    scores,features=[],[]
    for k in range(0,16,4):
        lp,h=score(reference,item["prompt"],item["completions"][k:k+4],tok.pad_token_id)
        scores.extend(lp.tolist())
        features.append(h.cpu().numpy())
    h=np.concatenate(features)
    if h.shape!=(16,896) or not np.isfinite(h).all() or not np.isfinite(scores).all():
        raise ValueError("Nonfinite cache")
    item.update(reference=scores,score_version="phase2-fp32-row-gemm")
    base=CACHE/f"{item['index']:03d}_{item['hash']}"
    with base.with_suffix(".npy.tmp").open("wb") as f:
        np.save(f,h)
    base.with_suffix(".npy.tmp").replace(base.with_suffix(".npy"))
    tmp=base.with_suffix(".tmp")
    tmp.write_text(json.dumps(item,ensure_ascii=False))
    tmp.replace(base.with_suffix(".json"))


def generate(bench):
    if bench:
        item = load_benchmark()
    tok,reference=load_model()
    CACHE.mkdir(exist_ok=True,parents=True)
    if bench:
        assert item["index"]==0
        save_scored(reference,tok,item)
        return
    tok,model=load_model(torch.bfloat16)
    existing=sorted(CACHE.glob("*.json"))
    done=set()
    for seq,p in enumerate(existing):
        old=json.loads(p.read_text())
        assert old["score_version"]=="phase2-fp32-row-gemm" and old["index"]==seq
        done.add(old["hash"])
    n=len(existing)
    pool=json.loads(Path("data/pool_index.json").read_text())
    for key,path,offset in pool:
        if n>=384:
            break
        if key in done or (CACHE/(key+".reject")).exists():
            continue
        started=time.monotonic()
        if shard(model,reference,tok,n,key,path,offset):
            n+=1
            print(n,key[:12],f"{time.monotonic()-started:.2f}","sec",flush=True)
    assert n==384
    manifest=[]
    replay=[]
    for seq,file in enumerate(sorted(CACHE.glob("*.json"))):
        item=json.loads(file.read_text())
        cs=item["completions"]
        texts=[normalize(tok.decode(c,skip_special_tokens=True)) for c in cs]
        hpath=file.with_suffix(".npy")
        h=np.load(hpath)
        assert len(texts)==16 and len(set(texts))==16 and "" not in texts
        assert h.shape==(16,896) and np.isfinite(h).all()
        assert len(item["reference"])==16 and np.isfinite(item["reference"]).all()
        assert item["index"]==seq and encode(tok,normalize(item["native"]["instruction"]))==item["prompt"]
        assert digest(normalize(item["native"]["instruction"]))==item["hash"]
        assert item["score_version"]=="phase2-fp32-row-gemm"
        if seq in (0,95,287,383):
            with torch.inference_mode():
                for j,c in enumerate(cs):
                    lp,mu=score(reference,item["prompt"],[c],tok.pad_token_id)
                    replay.append(dict(index=seq,response=j,lp_abs=abs(lp.item()-item["reference"][j]),
                                       hidden_max=float(np.max(abs(mu.cpu().numpy()[0]-h[j])))))
        manifest.append(dict(index=seq,prompt_hash=item["hash"],
                tokens_and_metadata_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                hidden_sha256=hashlib.sha256(hpath.read_bytes()).hexdigest()))
    hashes=[r["prompt_hash"] for r in manifest]
    assert len(hashes)==len(set(hashes))==384 and hashes==[r[0] for r in pool if not (CACHE/(r[0]+".reject")).exists()][:384]
    Path("results/cache_replay.json").write_text(json.dumps(replay,indent=2))
    assert max(r["lp_abs"] for r in replay)<=1e-4 and max(r["hidden_max"] for r in replay)<=1e-5
    Path("results/cache_manifest.json").write_text(json.dumps(manifest,indent=2))
    print("cache check passed",n,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--benchmark",action="store_true")
    opt=p.parse_args()
    with measured_gpu("phase2_rescore_first" if opt.benchmark else "phase2_cache"):
        generate(opt.benchmark)
