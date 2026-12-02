"""Dataset readers. Text and release user IDs are never written to result files."""
from collections import Counter, defaultdict
import gzip
from itertools import combinations, pairwise
import json
import math
from pathlib import Path
import re

from graphs import condition, digest, norm


class Reader:
    def __init__(self, root, manifest):
        self.root = root
        self.files = manifest["files"]
        self.counts = Counter()
        self.files_expected = {}

    def rows(self, name, columns=None):
        file, = [x for x in self.files if x["name"] == name]
        path = self.root / file["path"]
        assert path.stat().st_size == file["bytes"]
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq
            parquet = pq.ParquetFile(path)
            self.files_expected[name] = parquet.metadata.num_rows
            rows = (row for batch in parquet.iter_batches(batch_size=1024, columns=columns)
                    for row in batch.to_pylist())
        elif path.name.endswith((".jsonl", ".jsonl.gz")):
            rows = json_lines(path)
        elif path.suffix == ".json":
            rows = json_array(path)
        else:
            raise ValueError(f"Unsupported input {name}")
        self.counts[name] = 0
        for row in rows:
            self.counts[name] += 1
            yield row
        if name in self.files_expected:
            assert self.counts[name] == self.files_expected[name]

    def names(self, prefix=""):
        return sorted(x["name"] for x in self.files if x["name"].startswith(prefix))


def json_lines(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def json_array(path, chunk_size=2**20):
    """Read a top-level JSON array without loading the whole release."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as stream:
        data = stream.read(chunk_size).lstrip()
        if not data.startswith("["):
            raise ValueError("Expected top-level JSON array")
        data = data[1:]
        first = True
        while True:
            data = data.lstrip()
            while not data:
                data = stream.read(chunk_size).lstrip()
                if not data and stream.tell() == path.stat().st_size:
                    raise ValueError("Unclosed JSON array")
            if data.startswith("]"):
                if (data[1:] + stream.read()).strip():
                    raise ValueError("Trailing bytes after JSON array")
                return
            if not first:
                if not data.startswith(","):
                    raise ValueError("Missing JSON array separator")
                data = data[1:].lstrip()
                while not data:
                    data = stream.read(chunk_size).lstrip()
                    if not data and stream.tell() == path.stat().st_size:
                        raise ValueError("Truncated JSON array")
            while True:
                try:
                    value, end = decoder.raw_decode(data)
                    break
                except json.JSONDecodeError:
                    block = stream.read(chunk_size)
                    if not block:
                        raise
                    data += block
            yield value
            data = data[end:]
            first = False


def score(value):
    try:
        return not isinstance(value, bool) and math.isfinite(float(value))
    except (ValueError, TypeError, OverflowError):
        return False


def prompt_id(value):
    text = norm(value)
    return digest(text) if text else None


def endpoints(values):
    return [digest(text) if (text := norm(x)) else None for x in values]


def edge_set(pairs):
    return sorted({(min(a, b), max(a, b)) for a, b in pairs if a and b and a != b})


def pair_event(condition, prompt, a, b, who=None):
    ea, eb = endpoints((a, b))
    reason = ("no_shared_prompt" if prompt is None else "empty_endpoint" if not ea or not eb
              else "self_loop" if ea == eb else None)
    condition.event(prompt, edge_set([(ea, eb)]), len({x for x in (ea, eb) if x}), who, reason)


HH_MARKER = re.compile(r"(?:\A|\n\n)(Human|Assistant):")


MULTI_FIELDS = ("comparison_id", "text", "completion_a", "completion_b",
                "normal_worker_annotations", "expert_worker_annotations")


def multi_label(value):
    v = norm(value).lower()
    if v in {"tie", "equal", "both-are-equally-good"}:
        return 0.5
    if v.startswith("a-") or v in {"a", "response a"}:
        return 1
    if v.startswith("b-") or v in {"b", "response b"}:
        return 0
    raise ValueError(f"Unknown MultiPref preference enum: {v!r}")


def release_multi(reader):
    pairs = condition("MultiPref · released pairs")
    votes = condition("MultiPref · pooled individual votes", personalized=True)
    seen = {}
    ballots = {}
    for row in reader.rows(reader.names()[0], MULTI_FIELDS):
        p = prompt_id(row["text"])
        a, b = row["completion_a"], row["completion_b"]
        cid = row["comparison_id"]
        signature = (p, *endpoints((a, b)))
        assert cid not in seen or seen[cid] == signature, "conflicting comparison_id"
        if cid not in seen:
            pair_event(pairs, p, a, b)
            seen[cid] = signature
        else:
            pairs.ledger["duplicate_comparison_id_rows"] += 1
        for kind in MULTI_FIELDS[-2:]:
            for vote in row[kind] or []:
                who = vote["evaluator"]
                assert who
                y = multi_label(vote["overall_pref"])
                votes.ledger["raw_ballots"] += 1
                key = (cid, who)
                assert key not in ballots or ballots[key] == y, "conflicting ballots"
                if key in ballots:
                    votes.ledger["duplicate_ballots"] += 1
                    continue
                ballots[key] = y
                votes.ledger["tie_votes_before_exclusions"] += y == 0.5
                m_before = votes.ledger["retained_units"]
                pair_event(votes, p, a, b, who)
                votes.ledger["tie_votes_retained"] += y == 0.5 and votes.ledger["retained_units"] > m_before
    return [pairs, votes]


def prism_row(row, all_pairs, star):
    who = row["user_id"]
    turns = defaultdict(list)
    for msg in row["conversation_history"]:
        turns[msg["turn"]].append(msg)
    history = []
    recoverable = True
    for condition in (all_pairs, star):
        condition.identify(who)
        condition.ledger["conversations"] += 1
        condition.ledger["conversations_missing_user"] += not bool(who)
    for turn in sorted(turns):
        raw = turns[turn]
        prompts = [norm(m["content"]) for m in raw if m["role"] == "user"]
        candidates = [m for m in raw if m["role"] == "model"]
        if set(m["role"] for m in raw) - {"user", "model"}:
            raise ValueError("Unknown PRISM role")
        if len(prompts) != 1 or not prompts[0]:
            recoverable = False
        if recoverable:
            history.append(("user", prompts[0]))
        p = digest(history) if recoverable else None
        slots = [(norm(x["content"]), x["score"], x["if_chosen"]) for x in candidates]
        nodes = sorted({digest(text) for text, rating, _ in slots if text and score(rating)})
        picked = [(text, rating) for text, rating, chosen in slots if chosen is True]
        center = digest(picked[0][0]) if len(picked) == 1 and score(picked[0][1]) and picked[0][0] else None
        star_edges = edge_set((center, v) for v in nodes)
        clique_edges = list(combinations(nodes, 2))
        for condition, edges, missing in ((all_pairs, clique_edges, False), (star, star_edges, center is None)):
            reason = ("unrecoverable_history" if p is None else "no_unique_scored_choice" if missing
                      else "fewer_than_two_scored_candidates" if not edges else None)
            condition.ledger.update(candidate_slots=len(slots),
                              scored_slots=sum(score(rating) for _, rating, _ in slots),
                              distinct_nonempty_scored_slots=len(nodes))
            condition.event(p, edges, len(nodes), who, reason)
        if recoverable and len(picked) == 1 and picked[0][0]:
            history.append(("assistant", picked[0][0]))
        else:
            recoverable = False


def release_prism(reader):
    all_pairs = condition("PRISM · score all-pairs", personalized=True)
    star = condition("PRISM · chosen-vs-rest", personalized=True)
    for name in reader.names():
        for row in reader.rows(name):
            prism_row(row, all_pairs, star)
    return [all_pairs, star]


READERS = {"multi":release_multi, "prism":release_prism}
