"""Read immutable native sources, align canonical endpoints and observed labels."""
import csv
from collections import Counter, defaultdict
from itertools import combinations
import pyarrow.parquet as pq
from common import *

# Preserve the byte prefix of the published prompt identifiers.
PROMPT_DOMAIN = bytes.fromhex("5753357c")
DIMS=['helpfulness','honesty','instruction_following','truthfulness']
def pack(text,nodes,edges):
    order=sorted(nodes)
    idx={k:i for i,k in enumerate(order)}
    return dict(p=hashlib.sha256(PROMPT_DOMAIN + norm(text).encode()).hexdigest(),text=text,nodes=[nodes[k] for k in order],
                edges=[dict(a=idx[a],b=idx[b],**v) for (a,b),v in sorted(edges.items())])
def human():
    path=benchmark/'data/multipref/data/train-00000-of-00001.parquet'
    assert digest(path)==read('code/source_multipref.json')['sha256']['data/train-00000-of-00001.parquet']
    groups={}
    totals=Counter()
    seen={}
    benchmark_votes={}
    with (benchmark/'data/multipref_rater_votes.csv').open() as f:
        for row in csv.DictReader(f):
            benchmark_votes[(row['comparison_id'],row['rater'])]=float(row['overall_pref_a'])
    for row in pq.read_table(path).to_pylist():
        cid=row['comparison_id']
        prompt=row['text']
        text,ns,es=groups.setdefault(norm(prompt),(prompt,{},{}))
        endpoints=[row['completion_'+k] for k in 'ab']
        a,b=map(norm,endpoints)
        vals={}
        for kind in ('normal_worker_annotations','expert_worker_annotations'):
            for rec in row[kind] or []:
                who=rec['evaluator']
                v=rec['overall_pref'].lower().strip()
                if v in ('tie','equal','both-are-equally-good'): y=.5
                elif v.startswith('a-') or v in ('a','response a'): y=1.
                elif v.startswith('b-') or v in ('b','response b'): y=0.
                else: raise ValueError(v)
                assert y==benchmark_votes[cid,who] and vals.get(who,y)==y
                vals[who]=y
        totals.update(rows=1,raw_votes=len(vals),ties=sum(x==.5 for x in vals.values()))
        if a==b or not a or not b:
            totals['self_or_empty']+=1
            continue
        if cid in seen: assert seen[cid]==(norm(prompt),a,b)
        seen[cid]=(norm(prompt),a,b)
        ns.setdefault(a,endpoints[0]); ns.setdefault(b,endpoints[1])
        pair=tuple(sorted((a,b)))
        ballots=es.setdefault(pair,{})
        for who,y in vals.items():
            k=(cid,who)
            ballots[k]=y if a<b else 1-y
    result=[]
    for text,ns,es in groups.values():
        if not es: continue
        edges={}
        for k,bs in es.items():
            v=[y for _,y in sorted(bs.items())]
            edges[k]=dict(v=v,soft=float(np.mean(v)),overall=float(np.mean(v)))
        result.append(pack(text,ns,edges))
    totals.update(unique_raters=len({who for cid,who in benchmark_votes}),unique_comparison_ids=len(seen))
    return sorted(result,key=lambda x:x['p']),dict(totals)
def uf_item(x):
    cs=x['completions']
    if len(cs)!=4 or len({norm(c['response']) for c in cs})!=4 or any(not norm(c['response']) for c in cs): return
    ns={norm(c['response']):c['response'] for c in cs}
    scores={}
    for c in cs:
        dims=[]
        for name in DIMS:
            recs=c['annotations'].get(name)
            vals=[]
            for rec in recs if isinstance(recs,list) else [recs]:
                try: v=float(rec['Rating'])
                except (KeyError,ValueError,TypeError): continue
                if np.isfinite(v): vals.append(v)
            if not vals: return
            dims.append(np.mean(vals))
        scores[norm(c['response'])]=np.array(dims)
    edges={}
    for a,b in combinations(sorted(ns),2):
        v=(1+np.sign(scores[a]-scores[b]))/2
        edges[a,b]=dict(v=v.tolist(),soft=float(v.mean()),overall=float((1+np.sign(scores[a].mean()-scores[b].mean()))/2))
    return pack(x['instruction'],ns,edges)
def uf():
    path=benchmark/'data/native_accepted.jsonl'
    assert digest(path)==read('code/benchmark_provenance.json')['native_store_sha256']
    with path.open() as f: rows=[uf_item(json.loads(line)['native']) for line in f]
    return sorted((x for x in rows if x),key=lambda x:x['p'])
def structure(g):
    n=len(g['nodes'])
    parent=list(range(n))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    degree=Counter()
    for e in g['edges']:
        a,b=e['a'],e['b']
        parent[root(a)]=root(b)
        degree.update([a,b])
    m=len(g['edges']); c=len({root(i) for i in range(n)})
    shared=[i for i,e in enumerate(g['edges']) if min(degree[e['a']],degree[e['b']])>=2]
    eligible=[i for i in shared if any(v!=.5 for v in g['edges'][i]['v'])]
    return dict(n=n,m=m,c=c,q=n-c,cycles=m-n+c,shared=shared,eligible=eligible,anyshared=max(degree.values())>=2)
def summarize(gs):
    stats=[structure(g) for g in gs]
    return dict(prompts=len(gs),**{k:sum(x[k] for x in stats) for k in ['n','m','c','q','cycles','anyshared']},
         cyclic_prompts=sum(x['cycles']>0 for x in stats),both_shared=sum(len(x['shared']) for x in stats),
         eligible_edges=sum(len(x['eligible']) for x in stats),eligible_prompts=sum(bool(x['eligible']) for x in stats),
         topology_hist=dict(Counter(f"n{x['n']}_m{x['m']}_q{x['q']}" for x in stats)))
if __name__=='__main__':
    h,raw=human()
    u=uf()
    put(R/'graph_check.json',dict(utc=utc(),human=summarize(h),human_input=raw,uf_native384=summarize(u)))
    print(read(R/'graph_check.json'))

