"""Hybrid retrieval: full-text and dense arms fused by reciprocal rank, then an optional rerank.

Each arm returns its top `arm_k` chunks. Reciprocal rank fusion (RRF) gives a chunk
1 / (60 + rank) from each arm it appears in and sums; a chunk both arms like rises, a chunk one
arm loves and the other never saw still survives. The cross-encoder then rescores the fused top
`rerank_k`. Every hit keeps its rank in each stage so the evaluation can say where a gold passage
was lost: never retrieved, retrieved but not fused high enough, or fused and then reranked out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg

from . import store
from .embed import Embedder, Reranker
from .vectors import VectorIndex

RRF_K = 60
STAGES = ("fulltext", "dense", "fused", "reranked")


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


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked id lists; ties broken by id so results are reproducible."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    """Searches one chunking strategy's index with all four stages available."""

    def __init__(
        self,
        con: psycopg.Connection,
        strategy: str,
        index_root: Path,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        self.con = con
        self.strategy = strategy
        self.vectors = VectorIndex.load(index_root, strategy)
        self.embedder = embedder or Embedder(self.vectors.model)
        self._reranker = reranker
        self._rerank_on = reranker is not None

    def stages(self, question: str, *, arm_k: int = 20, rerank_k: int = 20) -> dict[str, list[str]]:
        """Ranked chunk ids per stage; `reranked` only when a reranker was given."""
        ft = [cid for cid, _ in store.fulltext(self.con, self.strategy, question, arm_k)]
        dn = [cid for cid, _ in self.vectors.search(self.embedder.query(question), arm_k)]
        fused = [cid for cid, _ in rrf([ft, dn])]
        out = {"fulltext": ft, "dense": dn, "fused": fused}
        if self._rerank_on and fused:
            head = fused[:rerank_k]
            rows = store.fetch_chunks(self.con, head)
            scores = self._reranker.score(question, [rows[c]["text"] for c in head])
            order = sorted(zip(head, scores, strict=True), key=lambda p: (-p[1], p[0]))
            out["reranked"] = [cid for cid, _ in order] + fused[rerank_k:]
        return out

    def search(self, question: str, k: int = 5, *, arm_k: int = 20, rerank_k: int = 20) -> list[Hit]:
        """The final top `k` hits with every stage's rank attached."""
        st = self.stages(question, arm_k=arm_k, rerank_k=rerank_k)
        final = st.get("reranked", st["fused"])[:k]
        rows = store.fetch_chunks(self.con, final)
        hits = []
        for i, cid in enumerate(final):
            ranks = {name: (ids.index(cid) + 1 if cid in ids else None) for name, ids in st.items()}
            hits.append(Hit(cid, 1.0 / (i + 1), ranks, rows.get(cid, {})))
        return hits
