"""Route raw votes into partition-specific stores; export only counts and hashed identifiers."""
import math
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from common import *

def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).split()) if isinstance(s,str) else ""

def parse(row, texts, counts):
    history=[]
    turns=defaultdict(list)
    for m in row["conversation_history"]:
        turns[m["turn"]].append(m)
    events=[]
    for t,msg in sorted(turns.items()):
        participants=[norm(x["content"]) for x in msg if x["role"]=="user"]
        if len(participants)!=1 or not participants[0]:
            counts["unrecoverable_turns"]+=1
            break
        history.append(("user",participants[0]))
        choices=[x for x in msg if x["role"]=="model"]
        picks=[x for x in choices if x["if_chosen"] is True]
        if len(picks)!=1 or not norm(picks[0]["content"]):
            counts["no_unique_choice"]+=1
            break
        rates=defaultdict(list)
        for x in choices:
            v=x.get("score")
            if norm(x["content"]) and type(v) in (float,int) and math.isfinite(v):
                rates[norm(x["content"])].append(float(v))
        winner=norm(picks[0]["content"])
        if winner in rates and len(rates)>=2 and type(picks[0]["score"]) in (float,int):
            p=key(history)
            ids={s:key(p,s) for s in rates}
            nodes=sorted(ids.values())
            scores={ids[s]:sum(v)/len(v) for s,v in rates.items()}
            events.append(dict(e=key(row["conversation_id"],t),p=p,ns=nodes,w=ids[winner],s=[scores[n] for n in nodes]))
            for s,n in ids.items():
                texts.setdefault(n,(tuple(history),s))
        else:
            counts["too_few_or_invalid_scored"]+=1
        history.append(("assistant",winner))
    return events

def main():
    assert digest(D/"conversations.jsonl")==obj("code/source_prism.json")["files"][0]["sha256"]
    groups=defaultdict(list)
    counts=Counter()
    texts={}
    dates=[]
    for row in map(json.loads,(D/"conversations.jsonl").open()):
        who=row["user_id"]
        cid=row["conversation_id"]
        date=row.get("generated_datetime")
        if date:
            date=datetime.fromisoformat(date.replace("Z","+00:00")).isoformat()
            dates.append(date)
        ev=parse(row,texts,counts)
        groups[who].append(dict(cid=cid,date=date,events=ev))
    repeated=Counter()
    selected=[]
    ids=set()
    all_nodes=Counter()
    for who,convs in sorted(groups.items(), key=lambda kv:key(81001,kv[0])):
        assert len(set(c["cid"] for c in convs))==len(convs)
        all_ev=[e for c in convs for e in c["events"]]
        rr=Counter(tuple(sorted((e["w"],b))) for e in all_ev for b in e["ns"] if b!=e["w"])
        repeated["participants_with_any_repeat"]+=any(x>1 for x in rr.values())
        repeated["distinct_within_user_repeated_pairs"]+=sum(x>1 for x in rr.values())
        all_nodes.update({n for e in all_ev for n in e["ns"]})
        use_time=all(c["date"] for c in convs)
        convs.sort(key=lambda c:(c["date"] if use_time else "",key(81002,who,c["cid"])))
        cut=len(convs)-math.ceil(len(convs)/4)
        tr=[e for c in convs[:cut] for e in c["events"]]
        te=[e for c in convs[cut:] for e in c["events"]]
        if not tr or not te:
            counts["ineligible_participants"]+=1
            continue
        counts["eligible_participants"]+=1
        if len(selected)<160:
            uid=key(81001,who)
            assert not ids.intersection(c["cid"] for c in convs)
            ids.update(c["cid"] for c in convs)
            selected.append((uid,tr,te,use_time,cut,len(convs)-cut))
    assert len(selected)==160
    selected_nodes=sorted({n for _,tr,te,*_ in selected for e in tr+te for n in e["ns"]})
    idx={n:i for i,n in enumerate(selected_nodes)}
    put(D/"texts.json",[(n,*texts[n]) for n in selected_nodes])
    split=[];train={};dev={};heldout={}
    for j,(u,tr,te,timed,nt,nv) in enumerate(selected):
        def convert(events):
            return [dict(e=e["e"],p=e["p"],ns=[idx[n] for n in e["ns"]],w=idx[e["w"]],s=e["s"]) for e in events]
        train[u]=convert(tr)
        (dev if j<32 else heldout)[u]=convert(te)
        split.append(dict(u=u,group="dev" if j<32 else "heldout",train_turns=len(tr),test_turns=len(te),train_convs=nt,test_convs=nv,time_order=timed))
    put(D/"train.json",train);put(D/"dev_test.json",dev);put(D/"heldout_test.json",heldout);put(R/"participants.json",split)
    put(R/"source_counts.json",dict(utc=now(),source=obj("code/source_prism.json"),participants=len(groups),conversations=sum(map(len,groups.values())),date_field="generated_datetime",date_range=[min(dates),max(dates)] if dates else [],date_count=len(dates),counts=dict(counts),repeat=dict(repeated),full_nodes=len(all_nodes),nodes_multiple_participants=sum(v>1 for v in all_nodes.values()),selected_nodes=len(idx),selected_nodes_shared_across_release_participants=sum(all_nodes[n]>1 for n in idx),selected_time_ordered=sum(x["time_order"] for x in split)))
    print("prepared",len(idx),"nodes",flush=True)

if __name__=="__main__": main()

