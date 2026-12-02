"""Create disjoint response pools; only the evaluation program joins test targets."""
from sources import *
h,raw=human()
u=uf()
assert summarize(h)['cycles']==summarize(h)['both_shared']==0
pool=[]; train=[]; test=[]; used_p=set(); used_r=set()
stats=Counter()
def take(rows,source,split,n,eligible):
    selected=0
    for g in rows:
        p=g['p']
        texts={key(norm(t)) for t in g['nodes']}
        if p in used_p or texts & used_r: continue
        if eligible and len(structure(g)['eligible'])!=6: continue
        used_p.add(p); used_r.update(texts)
        idx=len(pool)
        pool.append(dict(index=idx,p=p,text=g['text'],nodes=g['nodes'],source=source,split=split))
        obj=dict(index=idx,p=p,source=source,split=split,edges=g['edges'])
        (test if split=='test' else train).append(obj)
        selected+=1
        if selected==n: break
    assert selected==n,(source,split,selected,n)
    stats[source+'_'+split]=selected
take(h,'human','test',96,False)
take(u,'uf','test',64,False)
take(u,'uf','caltrain',16,True)
take(u,'uf','calval',16,False)
take(u,'uf','heldout',96,True)
put(DATA/'texts.json',pool)
put(DATA/'development.json',[x for x in train if x['split']!='heldout'])
put(DATA/'heldout_labels.json',[x for x in train if x['split']=='heldout'])
put(DATA/'test_labels.json',test)
split=[{k:g[k] for k in ('index','p','source','split')} | {'node_hashes':[key(norm(x)) for x in g['nodes']]} for g in pool]
put(R/'splits.json',split)
aud=dict(utc=utc(),sizes=stats,unique_prompts=len(used_p),unique_response_texts=len(used_r),
         all_nodes=sum(len(x['nodes']) for x in pool),cross_prompt_response_collisions=0,
         manifests={f.name:digest(f) for f in DATA.glob('*.json') if f.name in ['texts.json','development.json','heldout_labels.json','test_labels.json']})
put(R/'split_check.json',aud)
print(aud)

