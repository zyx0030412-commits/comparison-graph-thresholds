"""Exact comparison graph statistics from prompt-separated unordered pairs."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import unicodedata

WIDTHS = (896, 1536, 2048, 3584, 4096)
RANKS = (8, 16, 32, 64)


def norm(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).split())


def digest(value):
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(value.encode("utf-8")).digest()


def regime(q, d):
    if 2 * q < d:
        return "below"
    if q > 2 * d:
        return "above"
    return "near"


def percentile(values, prob):
    index = (len(values) - 1) * prob
    low, high = math.floor(index), math.ceil(index)
    return values[low] + (index - low) * (values[high] - values[low])


@dataclass
class Counts:
    m: int = 0
    e: int = 0
    V: int = 0
    c: int = 0
    q: int = 0

    def add(self, other):
        self.m += other.m
        self.e += other.e
        self.V += other.V
        self.c += other.c
        self.q += other.q

    def record(self):
        assert self.q == self.V - self.c and 0 <= self.q <= self.e <= self.m
        return dict(**asdict(self), repeated_pairs=self.m-self.e, simple_cycles=self.e-self.q,
                    multigraph_cycles=self.m-self.q, forest=self.e == self.q,
                    multigraph_forest=self.m == self.q)


class PromptGraph:
    __slots__ = ("vertices", "edges", "m")

    def __init__(self):
        self.vertices = {}
        self.edges = set()
        self.m = 0

    def add(self, left, right):
        a = self.vertices.setdefault(left, len(self.vertices))
        b = self.vertices.setdefault(right, len(self.vertices))
        assert a != b and max(a, b) < 2**32
        lo, hi = min(a, b), max(a, b)
        self.edges.add((lo << 32) | hi)
        self.m += 1

    def counts(self):
        n = len(self.vertices)
        parent = list(range(n))

        def root(i):
            while i != parent[i]:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        c = n
        for edge in self.edges:
            a, b = root(edge >> 32), root(edge & 0xFFFFFFFF)
            if a != b:
                parent[a] = b
                c -= 1
        return Counts(self.m, len(self.edges), n, c, n-c)


class Graphs:
    def __init__(self):
        self.prompts = defaultdict(PromptGraph)

    def add(self, prompt, edges):
        if edges:
            graph = self.prompts[prompt]
            for a, b in edges:
                graph.add(a, b)

    def summarize(self):
        cumulative = Counts()
        joint, m_hist, shapes = Counter(), Counter(), Counter()
        cyclic = 0
        for graph in self.prompts.values():
            x = graph.counts()
            cumulative.add(x)
            joint[(x.V, x.e, x.c, x.q)] += 1
            m_hist[x.m] += 1
            cyclic += x.e > x.q
            if x.e == 1:
                shape = "single_edge"
            elif x.V == 2*x.e:
                shape = "matching"
            elif x.c == 1 and x.e == x.q:
                shape = "connected_tree"
            elif x.c == 1 and x.e == x.V*(x.V-1)//2:
                shape = "connected_clique"
            elif x.e == x.q:
                shape = "other_forest"
            else:
                shape = "other_cyclic"
            shapes[shape] += 1
        assert sum(joint.values()) == len(self.prompts)
        assert sum(q*k for (_, _, _, q), k in joint.items()) == cumulative.q
        return dict(**cumulative.record(), prompts=len(self.prompts), cyclic_prompts=cyclic,
                    forest_prompts=len(self.prompts)-cyclic, structure=m_dict(joint),
                    prompt_m=dict(sorted(m_hist.items())), shapes=dict(shapes))


def m_dict(joint):
    return {"/".join(map(str, key)): count for key, count in sorted(joint.items())}


class condition:
    def __init__(self, name, personalized=False):
        self.name = name
        self.graphs = Graphs()
        self.participants = defaultdict(Graphs) if personalized else None
        self.ledger = Counter()
        self.native_k = Counter()

    def identify(self, who):
        if self.participants is not None and who:
            self.participants[who]

    def event(self, prompt, edges, k, who=None, reason=None):
        self.ledger["native_units"] += 1
        self.native_k[k] += 1
        if reason:
            self.ledger[reason] += 1
        self.identify(who)
        if prompt is None or not edges:
            self.ledger["excluded_units"] += 1
            return
        self.ledger["retained_units"] += 1
        self.graphs.add(prompt, edges)
        if self.participants is not None and who:
            self.participants[who].add(prompt, edges)

    def finalize(self):
        pooled = self.graphs.summarize()
        assert sum(self.native_k.values()) == self.ledger["native_units"]
        assert self.ledger["retained_units"] + self.ledger["excluded_units"] == self.ledger["native_units"]
        user_records = {}
        record = dict(name=self.name, **pooled, ledger=dict(self.ledger),
                      native_k=dict(sorted(self.native_k.items())),
                      capacity={d: regime(pooled["q"], d) for d in RANKS + WIDTHS})
        if self.participants is not None:
            for i, who in enumerate(sorted(self.participants), 1):
                user = self.participants[who].summarize()
                assert user["q"] <= pooled["q"] and user["m"] <= pooled["m"]
                user_records[f"u{i:05d}"] = user
            q = sorted(x["q"] for x in user_records.values())
            if q:
                ranges = {}
                for d in sorted(set(range(8, 65)) | set(WIDTHS)):
                    tally = Counter(regime(v, d) for v in q)
                    ranges[d] = {k: tally[k] for k in ("below", "near", "above")}
                record["participants"] = dict(n=len(q), zero=q.count(0), q_quantiles={
                    p: percentile(q, p/100) for p in (0, 10, 25, 50, 75, 90, 100)},
                    any_r_near=sum(4 <= v <= 128 for v in q), capacity=ranges)
        return record, user_records

