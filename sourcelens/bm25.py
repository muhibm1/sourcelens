"""BM25 over Postgres's own lexemes: the stemmer and stop list of the `english` configuration,
the ranking function of Okapi BM25.

Postgres's `ts_rank_cd` rewards how densely and how often query words appear and does not
discount words that appear in most chunks or chunks that are simply long. BM25 does both: a
word's weight falls with the share of chunks that contain it (inverse document frequency), and
a chunk's term counts are normalized by its length. Reusing Postgres's lexemes keeps the two
lexical arms comparable: same tokens, different ranking.
"""

from __future__ import annotations

import math
from collections import Counter

import psycopg


class BM25:
    """An in-memory BM25 index over (chunk_id, lexemes) pairs."""

    def __init__(self, docs: list[tuple[str, list[str]]], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids = [cid for cid, _ in docs]
        self.lengths = [len(lex) for _, lex in docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, (_, lex) in enumerate(docs):
            for term, tf in Counter(lex).items():
                self.postings.setdefault(term, []).append((i, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(
        self, query_lexemes: list[str], k: int, allowed: set[str] | None = None
    ) -> list[tuple[str, float]]:
        """Top `k` chunk ids by BM25 score, best first, ties by id; only `allowed` ids when given."""
        scores: dict[int, float] = {}
        for term in set(query_lexemes):
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            for i, tf in plist:
                if allowed is not None and self.ids[i] not in allowed:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / (self.avg_len or 1.0))
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], self.ids[kv[0]]))[:k]
        return [(self.ids[i], s) for i, s in ranked]

    @classmethod
    def from_store(cls, con: psycopg.Connection, strategy: str, column: str = "text") -> BM25:
        """Build the index from Postgres lexemes of a strategy's chunks: the full text, or one column."""
        if column == "text":
            expr = "title || ' ' || heading_path || ' ' || text"
        elif column in ("heading_path", "title"):
            expr = column
        else:
            raise ValueError(f"unknown column {column!r}")
        rows = con.execute(
            f"""SELECT chunk_id, tsvector_to_array(to_tsvector('english', {expr}))
                FROM chunks WHERE strategy = %s ORDER BY chunk_id""",
            (strategy,),
        ).fetchall()
        return cls([(r[0], list(r[1])) for r in rows])


def lexemes(con: psycopg.Connection, text: str) -> list[str]:
    """Stem and stop-filter a query the way the chunks were, through Postgres."""
    row = con.execute("SELECT tsvector_to_array(to_tsvector('english', %s))", (text,)).fetchone()
    return list(row[0]) if row and row[0] else []
