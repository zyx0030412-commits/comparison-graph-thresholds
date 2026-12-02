"""Native response extraction, with identical fixed-layout phase-2 scoring."""
import sys,time
from types import MethodType
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import reference
from gpu import measured_gpu
from common import *

def extract(model_name):
    source=benchmark/'data/model' if model_name=='05' else DATA/'model15'
    manifest=read('code/source_model.json' if model_name=='05' else 'code/source15.json')
    for name,h in manifest['sha256'].items():
        assert digest(source/name)==h,name
    tok=AutoTokenizer.from_pretrained(source,local_files_only=True)
    tok.padding_side='right'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    pool=read(DATA/'texts.json')
    with measured_gpu('native_features_'+model_name),torch.inference_mode():
        model=AutoModelForCausalLM.from_pretrained(source,torch_dtype=torch.float32,
              attn_implementation='eager',local_files_only=True).to('cuda').eval()
        for layer in model.modules():
            if isinstance(layer,torch.nn.Linear): layer.forward=MethodType(reference.row_linear,layer)
        def tokens(g):
            prompt=tok.apply_chat_template([{'role':'user','content':g['text']}],tokenize=True,add_generation_prompt=True)
            cs=[tok.encode(t,add_special_tokens=False) for t in g['nodes']]
            assert len(prompt)>0 and all(cs)
            return prompt[-256:],[c[:128] for c in cs],len(prompt),list(map(len,cs))
        def score(p,cs):
            lp,h=reference.forward_rows(model,p,cs,tok.pad_token_id)
            return lp.cpu().numpy(),h.cpu().numpy()
        checks=[]
        t=time.monotonic()
        for g in [x for x in pool if x['split']=='caltrain'][:4]:
            p,cs,*_=tokens(g)
            lp,h=score(p,cs); lr,hr=score(p,cs)
            for j,c in enumerate(cs):
                single,hidden=score(p,[c])
                r=p+c
                ids=torch.tensor([r+[tok.pad_token_id]*(384-len(r))],device='cuda')
                pos=torch.arange(384,device='cuda')[None,:]
                o=model(ids,attention_mask=(pos<len(r)).long(),position_ids=pos,output_hidden_states=True,use_cache=False)
                logits=o.logits[0,len(p)-1:len(r)-1].double()
                direct=(logits[torch.arange(len(c),device='cuda'),torch.tensor(c,device='cuda')]-logits.logsumexp(-1)).sum().item()
                hi=o.hidden_states[-1][0,len(p):len(r)].double().mean(0).float().cpu().numpy()
                checks.append([max(abs(single[0]-lp[j]),abs(direct-lp[j]),abs(lr[j]-lp[j])),
                               max(np.max(abs(h[j]-hi)),np.max(abs(h[j]-hidden[0])),np.max(abs(h[j]-hr[j])))])
                del o,logits
        a,b=np.max(checks,axis=0)
        estimate=(time.monotonic()-t)*len(pool)/4
        passed=a<=1e-4 and b<=1e-5
        put(R/f'parity_{model_name}.json',dict(utc=utc(),samples=len(checks),sequence=a,hidden=b,passed=passed,
                conservative_projected_seconds=estimate))
        assert passed and estimate < (12*3600-600)
        X=[]; scores=[]; ptr=[0]; rows=[]
        for g in pool:
            p,cs,plen,clens=tokens(g)
            lp,h=score(p,cs)
            assert np.all(np.isfinite(lp)) and np.all(np.isfinite(h))
            X.extend(h); scores.extend(lp); ptr.append(len(X))
            rows.append(dict(index=g['index'],prompt_length=plen,lengths=clens,prefix_collisions=len(cs)-len(set(map(tuple,cs)))))
        np.savez(DATA/f'features_{model_name}.npz',X=np.array(X),lp=np.array(scores),ptr=np.array(ptr))
        put(R/f'tokens_{model_name}.json',rows)
        print('features',model_name,len(X),flush=True)
if __name__=='__main__': extract(sys.argv[1])

