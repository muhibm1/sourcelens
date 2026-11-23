"""Hybrid retrieval: full-text and dense arms fused by reciprocal rank, then an optional rerank.

Two lexical arms are computed, Postgres `ts_rank_cd` and BM25 over the same lexemes, but only
BM25 is fused with the dense arm by default; `ts_rank_cd` is reported so the comparison stays
visible. An optional third arm, `headings`, is BM25 over heading paths alone (title and section
headings), for questions whose words match what a section is called rather than what it says.
`arms` names which arms are fused.
Each arm returns its top `arm_k` chunks. Reciprocal rank fusion (RRF) gives a chunk
1 / (60 + rank) from each arm it appears in and sums; a chunk both arms like rises, a chunk one
arm loves and the other never saw still survives. The cross-encoder then rescores the fused top
`rerank_k`. Every hit keeps its rank in each stage so the evaluation can say where a gold passage
was lost: never retrieved, retrieved but not fused high enough, or fused and then reranked out.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from . import store
from .access import Policy, prefixes
from .bm25 import BM25, lexemes
from .embed import Embedder, Reranker
from .vectors import VectorIndex

RRF_K = 60
RANK_PRIOR = 0.5  # 0 is the reranker alone; chosen on dev, dev2 and dev3, see the report
STAGES = ("fulltext", "bm25", "dense", "headings", "fused", "reranked")
# A clause boundary: ", and" or " and" followed by a word that starts a new question.
_CLAUSE = re.compile(
    r",?\s+and\s+(?=(?:what|how|is|are|does|do|can|could|who|where|when|will|should|which)\b)",
    re.IGNORECASE,
)


def clauses(question: str) -> list[str]:
    """Split a two-part question at ' and <question word>'; a one-part question comes back whole."""
    parts = [p.strip(" ,?") for p in _CLAUSE.split(question)]
    parts = [p for p in parts if len(p.split()) >= 3]
    return parts if len(parts) > 1 else [question]


def interleave(lists: list[list[str]]) -> list[str]:
    """Rank 1 of each list, then rank 2 of each, without repeats; the merge for split questions."""
    out: list[str] = []
    seen: set[str] = set()
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x) and x[i] not in seen:
                seen.add(x[i])
                out.append(x[i])
    return out


@dataclass
class Hit:
    """One returned chunk and how each stage ranked it (None = not reached)."""

    chunk_id: str
    score: float
    ranks: dict[str, int | None] = field(default_factory=dict)
    row: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Plain data for JSON output."""
        return {
            "chunk_id": self.chunk_id,
            "score": round(self.score, 6),
            "ranks": self.ranks,
            "path": self.row.get("path"),
            "heading_path": self.row.get("heading_path"),
            "text": self.row.get("text"),
        }


def _lap(t0: float) -> float:
    """Milliseconds since `t0`."""
    return (time.perf_counter() - t0) * 1000


def rrf(
    rankings: list[list[str]], k: int = RRF_K, weights: list[float] | None = None
) -> list[tuple[str, float]]:
    """Fuse ranked id lists, each arm's share scaled by its weight; ties broken by id."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + weight / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def rerank_order(head: list[str], scores: list[float], prior: float = RANK_PRIOR) -> list[str]:
    """Order the fused head by reranker score less `prior * log(1 + fused position)`.

    With `prior` 0 this is the reranker alone. A small prior breaks the reranker's near-ties in
    favor of what fusion already ranked high; round four in the report measured it.
    """
    adj = [s - prior * math.log(1 + i) for i, s in enumerate(scores)]
    return [c for c, _ in sorted(zip(head, adj, strict=True), key=lambda p: (-p[1], p[0]))]


class Retriever:
    """Searches one chunking strategy's index with all four stages available."""

    def __init__(
        self,
        con: psycopg.Connection,
        strategy: str,
        index_root: Path,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        rerank_chars: int | None = None,
        rank_prior: float = RANK_PRIOR,
        arms: str = "bm25,dense",
        policy: Policy | None = None,
    ):
        self.con = con
        self.strategy = strategy
        self.policy = policy or Policy.default()
        self._allowed: dict[frozenset[str], tuple[list[str], set[str]]] = {}
        self.vectors_root = index_root
        self.vectors = VectorIndex.load(index_root, strategy)
        self.embedder = embedder or Embedder(self.vectors.model)
        self._reranker = reranker
        self._rerank_on = reranker is not None
        self.rerank_chars = rerank_chars
        self.rank_prior = rank_prior
        self.bm25 = BM25.from_store(con, strategy)
        parsed = [a.strip().split(":") for a in arms.split(",") if a.strip()]
        self.arms = tuple(a[0] for a in parsed)
        self.weights = [float(a[1]) if len(a) > 1 else 1.0 for a in parsed]
        self.headings = (
            BM25.from_store(con, strategy, column="heading_path") if "headings" in self.arms else None
        )
        self.timings: dict[str, float] = {}

    def allowed(self, groups: frozenset[str] | None) -> tuple[list[str] | None, set[str] | None]:
        """(path patterns, chunk ids) an asker may see; (None, None) when nothing is filtered."""
        if groups is None:
            return None, None
        if groups not in self._allowed:
            sections = tuple(sorted(store.sections(self.con, self.strategy)))
            pats = prefixes(self.policy.readable_sections(groups, sections))
            self._allowed[groups] = (pats, store.chunk_ids_under(self.con, self.strategy, pats))
        return self._allowed[groups]

    def stages(
        self,
        question: str,
        *,
        arm_k: int = 20,
        rerank_k: int = 20,
        groups: frozenset[str] | None = None,
        split: bool = False,
    ) -> dict[str, list[str]]:
        """Ranked chunk ids per stage; `reranked` only when a reranker was given.

        With `groups`, every arm ranks only the chunks the policy lets those groups read. With
        `split`, a two-part question is retrieved once per part and each stage's lists are
        interleaved, so each part's best passage reaches the top.
        """
        if split and len(parts := clauses(question)) > 1:
            runs = [self.stages(p, arm_k=arm_k, rerank_k=rerank_k, groups=groups) for p in parts]
            return {name: interleave([r[name] for r in runs]) for name in runs[0]}
        pats, ids = self.allowed(groups)
        t = time.perf_counter()
        ft = [cid for cid, _ in store.fulltext(self.con, self.strategy, question, arm_k, pats)]
        self.timings["fulltext"] = _lap(t)
        t = time.perf_counter()
        bm = [cid for cid, _ in self.bm25.search(lexemes(self.con, question), arm_k, ids)]
        self.timings["bm25"] = _lap(t)
        t = time.perf_counter()
        dn = [cid for cid, _ in self.vectors.search(self.embedder.query(question), arm_k, ids)]
        self.timings["dense"] = _lap(t)
        out = {"fulltext": ft, "bm25": bm, "dense": dn}
        if self.headings is not None:
            t = time.perf_counter()
            out["headings"] = [
                cid for cid, _ in self.headings.search(lexemes(self.con, question), arm_k, ids)
            ]
            self.timings["headings"] = _lap(t)
        fused = [cid for cid, _ in rrf([out[a] for a in self.arms], weights=self.weights)]
        out["fused"] = fused
        if self._rerank_on and fused:
            t = time.perf_counter()
            head = fused[:rerank_k]
            rows = store.fetch_chunks(self.con, head)
            texts = [
                rows[c]["text"][: self.rerank_chars] if self.rerank_chars else rows[c]["text"] for c in head
            ]
            scores = self._reranker.score(question, texts)
            out["reranked"] = rerank_order(head, scores, self.rank_prior) + fused[rerank_k:]
            self.timings["rerank"] = _lap(t)
        return out

    def search(
        self,
        question: str,
        k: int = 5,
        *,
        arm_k: int = 20,
        rerank_k: int = 20,
        groups: frozenset[str] | None = None,
    ) -> list[Hit]:
        """The final top `k` hits with every stage's rank attached."""
        st = self.stages(question, arm_k=arm_k, rerank_k=rerank_k, groups=groups)
        final = st.get("reranked", st["fused"])[:k]
        rows = store.fetch_chunks(self.con, final)
        hits = []
        for i, cid in enumerate(final):
            ranks = {name: (ids.index(cid) + 1 if cid in ids else None) for name, ids in st.items()}
            hits.append(Hit(cid, 1.0 / (i + 1), ranks, rows.get(cid, {})))
        return hits
