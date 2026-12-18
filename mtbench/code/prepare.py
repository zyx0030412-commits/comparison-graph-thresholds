"""Nodes, texts and non-tie votes of MT-Bench human and GPT-4 pairwise judgments."""
import json
from pathlib import Path
import pandas as pd

W = Path(__file__).resolve().parents[1]
MODELS = ['alpaca-13b', 'claude-v1', 'gpt-3.5-turbo', 'gpt-4', 'llama-13b', 'vicuna-13b-v1.2']


def main():
    h = pd.read_parquet(W/'data/human.parquet')
    g = pd.read_parquet(W/'data/gpt4_pair.parquet')
    conv = {}
    for d in (h, g):
        for r in d.itertuples():
            for m, c in ((r.model_a, r.conversation_a), (r.model_b, r.conversation_b)):
                t = [[x['role'], x['content']] for x in c]
                assert conv.setdefault((int(r.question_id), m), t) == t
    qids = sorted({q for q, _ in conv})
    assert len(qids) == 80
    nodes = [(q, t, m) for q in qids for t in (1, 2) for m in MODELS]
    idx = {k: i for i, k in enumerate(nodes)}
    texts = []
    for q, t, m in nodes:
        c = conv[q, m]
        assert [r for r, _ in c] == ['user', 'assistant', 'user', 'assistant']
        hist = c[:1] if t == 1 else c[:3]
        texts.append(dict(q=q, turn=t, model=m, history=hist, response=c[1 if t == 1 else 3][1]))
    votes = {}
    for name, d in (('human', h), ('gpt4', g)):
        rows = []
        for r in d.itertuples():
            a = idx[int(r.question_id), int(r.turn), r.model_a]
            b = idx[int(r.question_id), int(r.turn), r.model_b]
            # winner coded 1 if a wins, 0 if b wins, .5 for any tie
            w = {'model_a': 1., 'model_b': 0.}.get(r.winner, .5)
            rows.append(dict(a=a, b=b, y=w, judge=r.judge, q=int(r.question_id), turn=int(r.turn)))
        votes[name] = rows
    (W/'data/nodes.json').write_text(json.dumps(texts, ensure_ascii=False), encoding='utf8')
    (W/'data/votes.json').write_text(json.dumps(votes))
    print(len(texts), {k: len(v) for k, v in votes.items()})


if __name__ == '__main__':
    main()
