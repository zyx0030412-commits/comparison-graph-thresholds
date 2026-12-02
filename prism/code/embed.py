"""Frozen fp32 extraction and independent development-only parity."""
import os
import sys,os,time
from types import MethodType
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import *
from gpu import measured_gpu
from reference import row_linear, forward_rows

def main(tag):
    src=Path(__file__).resolve().parents[2] / "frozen_benchmark/data/model" if tag=="05" else D/"model15"
    manifest=obj("code/source_model.json" if tag=="05" else "code/source15.json")
    for name,h in manifest["sha256"].items(): assert digest(src/name)==h,name
    texts=obj(D/"texts.json"); train=obj(D/"train.json")
    participants=obj(R/"participants.json")
    events=[e for u in participants if u["group"]=="dev" for e in train[u["u"]]][:4]
    tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    history_cache={}
    inputs=[]
    for _,h,s in texts:
        hist=tuple(map(tuple,h))
        if hist not in history_cache:
            messages=[{"role":r,"content":c} for r,c in hist]
            history_cache[hist]=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)[-256:]
        c=tok.encode(s,add_special_tokens=False)[:128]
        assert c and history_cache[hist]
        inputs.append((history_cache[hist],c))
    prev=sum(json.loads(x)["seconds"] for x in read(R/"gpu_usage.jsonl").splitlines()) if (R/"gpu_usage.jsonl").exists() else 0
    start=time.monotonic()
    with measured_gpu("embeddings_"+tag),torch.inference_mode():
        model=AutoModelForCausalLM.from_pretrained(src,torch_dtype=torch.float32,attn_implementation="eager",local_files_only=True).to("cuda").eval()
        for module in model.modules():
            if isinstance(module,torch.nn.Linear):module.forward=MethodType(row_linear,module)
        def score(p,cs):
            a,b=forward_rows(model,p,cs,tok.pad_token_id)
            return a.cpu().numpy(),b.cpu().numpy()
        lp_delta=[];h_delta=[]
        for e in events:
            ids=e["ns"];p=inputs[ids[0]][0]
            for st in range(0,len(ids),3):
                cs=[inputs[n][1] for n in ids[st:st+3]]
                lp,h=score(p,cs);lr,hr=score(p,cs)
                for j,c in enumerate(cs):
                    ls,hs=score(p,[c]);seq=p+c
                    tokens=torch.tensor([seq+[tok.pad_token_id]*(384-len(seq))],device="cuda")
                    pos=torch.arange(384,device="cuda")[None,:]
                    full=model(tokens,attention_mask=(pos<len(seq)).long(),position_ids=pos,output_hidden_states=True,use_cache=False)
                    logits=full.logits[0,len(p)-1:len(seq)-1].double()
                    direct=(logits[torch.arange(len(c),device="cuda"),torch.tensor(c,device="cuda")]-logits.logsumexp(-1)).sum().item()
                    ref=full.hidden_states[-1][0,len(p):len(seq)].double().mean(0).float().cpu().numpy()
                    lp_delta.extend([abs(ls[0]-lp[j]),abs(lr[j]-lp[j]),abs(direct-lp[j])])
                    h_delta.extend([np.max(abs(hs[0]-h[j])),np.max(abs(hr[j]-h[j])),np.max(abs(ref-h[j]))])
                    del logits,full
        a=float(max(lp_delta));b=float(max(h_delta))
        put(R/f"parity_{tag}.json",dict(utc=now(),response_checks=len(lp_delta)//3,logprob=a,hidden=b,passed=a<=1e-4 and b<=1e-5))
        assert a<=1e-4 and b<=1e-5
        X=np.empty((len(texts),model.config.hidden_size),np.float32);lp=np.empty(len(texts))
        from collections import defaultdict
        groups=defaultdict(list)
        for i,(p,c) in enumerate(inputs):groups[tuple(p)].append(i)
        done=0
        for p,rows in groups.items():
            for st in range(0,len(rows),2):
                ids=rows[st:st+2]
                lp[ids],X[ids]=score(list(p),[inputs[i][1] for i in ids])
            done+=len(rows)
            if done%200 < len(rows):
                print(tag,done,len(texts),f"{time.monotonic()-start:.1f}",flush=True)
            if prev+time.monotonic()-start>35950:raise TimeoutError("GPU time budget")
        assert np.isfinite(X).all() and np.isfinite(lp).all()
        np.savez(D/f"features_{tag}.npz",X=X,lp=lp)
        put(R/f"features_{tag}.json",dict(nodes=len(X),hidden=X.shape[1],revision=manifest["revision"],sha256=digest(D/f"features_{tag}.npz"),utc=now()))
if __name__=="__main__":main(sys.argv[1])

