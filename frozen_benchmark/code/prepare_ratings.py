"""Descriptive validation of rating-derived comparisons and independent human revotes."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import json

import numpy as np
import pyarrow.parquet as pq
from corpus import digest,normalize


def native():
    rows=[]
    counts=Counter()
    for f in sorted(Path("data/rollouts").glob("*.json")):
        item=json.loads(f.read_text())
        comps=item["native"]["completions"]
        nums=[]
        for c in comps:
            dims=[]
            for key,entries in c.get("annotations",{}).items():
                if not isinstance(entries,list):
                    entries=[entries]
                vals=[]
                for rec in entries:
                    try:
                        v=float(rec["Rating"])
                    except (ValueError,TypeError,KeyError):
                        continue
                    if np.isfinite(v):
                        vals.append(v)
                if vals:
                    dims.append(np.mean(vals))
            nums.append(float(np.mean(dims)) if dims else np.nan)
            counts["rated_nodes" if dims else "missing_node_scores"]+=1
        counts["prompts"]+=1
        counts["native_nodes"]+=len(nums)
        for i,j in combinations(range(len(nums)),2):
            if not np.isfinite([nums[i],nums[j]]).all():
                continue
            label=(1+np.sign(nums[i]-nums[j]))/2
            rows.append([item["hash"],i,j,nums[i],nums[j],label])
            counts["derived_pairs"]+=1
            counts["ties"]+=int(label==.5)
    with Path("results/native_pairs.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["prompt_hash","i","j","node_score_i","node_score_j","preference_i"])
        out.writerows(rows)
    return dict(counts)


def human():
    rows=pq.read_table("data/multipref/data/train-00000-of-00001.parquet").to_pylist()
    bypair=defaultdict(dict)
    edge={}
    unknown=Counter()
    conflicts=Counter()
    for row in rows:
        key=row["comparison_id"]
        edge[key]=(row["prompt_id"],digest(normalize(row["completion_a"])),digest(normalize(row["completion_b"])))
        for kind in ("normal_worker_annotations","expert_worker_annotations"):
            for item in row[kind] or []:
                v=item["overall_pref"].lower().strip()
                if v in ("tie","equal","both-are-equally-good"):
                    y=.5
                elif v.startswith("a-") or v in ("a","response a"):
                    y=1.
                elif v.startswith("b-") or v in ("b","response b"):
                    y=0.
                else:
                    unknown[v]+=1
                    continue
                who=item["evaluator"]
                if who in bypair[key]:
                    conflicts["duplicate_rater_records"]+=1
                    conflicts["conflicting"]+=int(bypair[key][who]!=y)
                else:
                    bypair[key][who]=y
    stats={"input_pairs":len(rows),"parsed_pairs":len(bypair),"unparsed":dict(unknown),
           "duplicate_records":dict(conflicts)}
    if not bypair:
        raise ValueError("No human votes recognized")
    with Path("data/multipref_rater_votes.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["comparison_id","rater","overall_pref_a"])
        for key,ballots in sorted(bypair.items()):
            w.writerows((key,who,preference) for who,preference in sorted(ballots.items()))
    raters=set()
    seen=defaultdict(Counter)
    output=[]
    byprompt=defaultdict(list)
    for key,votes in sorted(bypair.items()):
        prompt,a,b=edge[key]
        raters.update(votes)
        seen[prompt].update([a,b])
        vals=np.array([votes[w] for w in sorted(votes)])
        decisive=vals[vals!=.5]
        h=float(vals.mean())
        drop=float(decisive.mean()) if len(decisive) else None
        halves=np.nan if len(vals)<2 else vals[::2].mean()-vals[1::2].mean()
        byprompt[prompt].append((a,b,halves))
        output.append([key,len(vals),len(vals)-len(decisive),h,drop,halves])
    with Path("results/human_votes.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["comparison_id","unique_raters","ties","half_tie_rate","drop_tie_rate","rater_split_gap"])
        writer.writerows(output)
    cycle=cut=0.
    sub=0
    for prompt,edges in byprompt.items():
        edges=[e for e in edges if np.isfinite(e[2]) and e[0]!=e[1]]
        nodes=list({x for a,b,_ in edges for x in (a,b)})
        if not edges or len(nodes)>=2*len(edges):
            continue
        B=np.zeros((len(edges),len(nodes)))
        r=np.array([s for _,_,s in edges])
        for i,(a,b,_) in enumerate(edges):
            B[i,nodes.index(a)]=1
            B[i,nodes.index(b)]=-1
        visible=B @ np.linalg.lstsq(B,r,rcond=1e-12)[0]
        cut+=float(visible@visible)
        cycle+=float(np.sum((r-visible)**2))
        sub+=1
    counts=np.array([[n,t] for _,n,t,*_ in output])
    deltas=[abs(h-d) for *_,h,d,_ in output if d is not None]
    stats.update(unique_humans=len(raters),votes=int(counts[:,0].sum()),ties=int(counts[:,1].sum()),
                 median_raters=float(np.median(counts[:,0])),mean_abs_tie_sensitivity=float(np.mean(deltas)),
                 unique_prompts=len(seen),shared_node_prompts=sum(max(c.values())>1 for c in seen.values()),
                 repeated_node_subgraphs_with_split_votes=sub,visible_split_energy=cut,cycle_split_energy=cycle)
    return stats


def main():
    files=sorted(Path("data/rollouts").glob("*.json"))
    rejected=list(Path("data/rollouts").glob("*.reject"))
    counts=Counter()
    all_hashes=[]
    for f in files+rejected:
        item=json.loads(f.read_text())
        for k in ["attempts","empty","duplicates"]:
            counts[k]+=item[k]
        if "completions" in item:
            counts["completion_tokens"]+=sum(map(len,item["completions"]))
            all_hashes.append(item["hash"])
    counts.update(accepted=len(files),rejected=len(rejected))
    native_store=Path("data/native_accepted.jsonl")
    with native_store.open("w") as out:
        for f in files:
            item=json.loads(f.read_text())
            print(json.dumps({"hash":item["hash"],"native":item["native"]},ensure_ascii=False),file=out)
    with native_store.open("rb") as reader:
        native_hash=hashlib.file_digest(reader,"sha256").hexdigest()
    result=dict(rollouts=dict(counts),native_store_sha256=native_hash,splits=[digest("\n".join(v)) for v in [all_hashes[:96],all_hashes[96:288],all_hashes[288:]]],
                native=native(),multipref=human())
    Path("results/label_provenance.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
if __name__=="__main__":
    main()

