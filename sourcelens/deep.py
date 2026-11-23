"""Deep retrieval: the model widens the search, code builds the pool, the model orders the pool.

The local stages (BM25, dense, fusion, cross-encoder) find the right passage when a question uses
the page's words and lose it when it does not; the report traced the held-out loss to that gap.
This module adds two model steps around them, and nothing else changes:

1. `expand`: one call turns the question into a few short searches in the handbook's words and
   one hypothetical passage written the way the handbook would state the answer. Every one of
   them, plus the question as asked, runs through the same local BM25 and dense arms.
2. Code fuses all of those rankings by reciprocal rank into one pool, and the local
   cross-encoder scores the pool against the question as asked.
3. `judge`: one call shows the model the pool, numbered, and asks which passages state what the
   question asks, best first. Its picks go to the top, in its order; every other pooled passage
   follows in the cross-encoder's order, so a passage is never dropped, only moved.

The model never sees the gold set, never decides what counts as correct, and cannot add a
passage that the local search did not return. Every stage keeps its own ranking, so the
evaluation can still say whether a miss was lost in the search (never pooled) or in the order.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from . import answer as ans
from . import store
from .bm25 import lexemes
from .retrieve import Retriever, rerank_order, rrf

EXPAND_SYSTEM = (
    "You help search a company handbook (GitLab's public handbook: people policies, benefits, "
    "time off, expenses, finance, legal, hiring, communication and how the company works). An "
    "employee asked the question below in their own words. The handbook may use different words "
    "for the same thing. Write what a search needs to find the passage that answers it.\n"
    "Reply with JSON only, in this shape:\n"
    '{"queries": ["...", "...", "..."], "passage": "..."}\n'
    "queries: three short searches (4 to 12 words each), each naming the topic the way a "
    "handbook page or heading would, using different likely terms. passage: two or three "
    "sentences written as the handbook itself would state the answer, with the policy terms a "
    "handbook would use. Do not answer from knowledge of GitLab; guessing the wording is enough."
)

JUDGE_SYSTEM = (
    "You rank handbook passages for an employee's question. Each passage is numbered and shows "
    "its page and heading. Pick the passages that state what the question asks: the specific "
    "rule, number, step or answer, for the situation, place or group the question is about. A "
    "passage that is only on the same topic ranks below one that gives the answer. If the "
    "question has two parts, include the best passage for each part. Reply with JSON only: "
    '{"ranked": [n, n, ...]}, the passage numbers best first, at most 10, and an empty list if '
    "none of them answers it."
)

JUDGE_MODEL = "claude-sonnet-5-5"  # Haiku expands; the judge needs the stronger model, see the report

_JSON = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(frozen=True)
class Expansion:
    """The searches the model proposed for one question."""

    queries: tuple[str, ...]
    passage: str

    def all(self, question: str) -> list[str]:
        """The question as asked, then every search, without repeats or empties."""
        out: list[str] = []
        for q in (question, *self.queries, self.passage):
            q = q.strip()
            if q and q not in out:
                out.append(q)
        return out


def _parse(text: str) -> dict[str, Any]:
    """The first JSON object in a reply, or {} when there is none."""
    m = _JSON.search(text or "")
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


def expand(
    provider: ans.Provider, question: str, system: str = EXPAND_SYSTEM
) -> tuple[Expansion, ans.Completion]:
    """Searches in the corpus's words; an unreadable reply leaves just the question."""
    c = provider.complete(system, f"Question: {question}", max_tokens=400)
    d = _parse(c.text)
    queries = tuple(str(q) for q in d.get("queries", []) if isinstance(q, str))[:5]
    passage = d.get("passage", "")
    return Expansion(queries, passage if isinstance(passage, str) else ""), c


def format_pool(rows: list[dict[str, Any]], chars: int) -> str:
    """Numbered passages with page and heading, each cut to `chars` characters."""
    parts = []
    for i, row in enumerate(rows, start=1):
        where = row["path"].removeprefix("content/handbook/").removeprefix("content/wix/article/")
        if row.get("heading_path"):
            where += " > " + row["heading_path"]
        body = " ".join(row["text"].split())
        if len(body) > chars:
            body = body[:chars] + " ..."
        parts.append(f"[{i}] ({where})\n{body}")
    return "\n\n".join(parts)


def judge(
    provider: ans.Provider,
    question: str,
    rows: list[dict[str, Any]],
    chars: int = 1500,
    system: str = JUDGE_SYSTEM,
) -> tuple[list[int], ans.Completion]:
    """Zero-based positions the model ranked as answering, best first, valid and distinct only."""
    user = f"Question: {question}\n\nPassages:\n\n{format_pool(rows, chars)}"
    c = provider.complete(system, user, max_tokens=200)
    picks: list[int] = []
    for n in _parse(c.text).get("ranked", []) or []:
        if isinstance(n, int) and 1 <= n <= len(rows) and n - 1 not in picks:
            picks.append(n - 1)
    return picks, c


@dataclass
class DeepResult:
    """Every stage's ranking for one question, plus the model's output."""

    stages: dict[str, list[str]]
    expansion: Expansion | None = None
    picks: list[int] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


class DeepRetriever:
    """Wraps a `Retriever` (which must have a reranker) with the expand and judge steps."""

    def __init__(
        self,
        base: Retriever,
        provider: ans.Provider,
        *,
        arm_k: int = 20,
        pool_k: int = 30,
        judge_chars: int = 1500,
        expand_on: bool = True,
        judge_on: bool = True,
        cross_encode: bool = False,
        judge_provider: ans.Provider | None = None,
        expand_system: str = EXPAND_SYSTEM,
        judge_system: str = JUDGE_SYSTEM,
    ):
        if cross_encode and base._reranker is None:
            raise ValueError("cross_encode needs a retriever with the cross-encoder")
        self.base = base
        self.provider = provider
        self.arm_k = arm_k
        self.pool_k = pool_k
        self.judge_chars = judge_chars
        self.expand_on = expand_on
        self.judge_on = judge_on
        self.cross_encode = cross_encode
        self.judge_provider = judge_provider or provider
        self.expand_system = expand_system
        self.judge_system = judge_system

    def _arms(self, query: str, ids: set[str] | None) -> list[list[str]]:
        """BM25 and dense rankings for one search."""
        b = self.base
        bm = [cid for cid, _ in b.bm25.search(lexemes(b.con, query), self.arm_k, ids)]
        dn = [cid for cid, _ in b.vectors.search(b.embedder.query(query), self.arm_k, ids)]
        return [bm, dn]

    def pool(
        self, question: str, expansion: Expansion | None, groups: frozenset[str] | None = None
    ) -> dict[str, list[str]]:
        """The local stages: the question alone, every search fused, and the cross-encoded pool."""
        b = self.base
        _, ids = b.allowed(groups)
        searches = expansion.all(question) if expansion else [question]
        rankings: list[list[str]] = []
        for q in searches:
            rankings.extend(self._arms(q, ids))
        asked = [c for c, _ in rrf(rankings[:2])]
        fused = [c for c, _ in rrf(rankings)]
        head = fused[: self.pool_k]
        if not self.cross_encode:
            return {"asked": asked, "expanded": fused, "pool": fused}
        rows = store.fetch_chunks(b.con, head)
        scores = b._reranker.score(question, [rows[c]["text"] for c in head])
        reranked = rerank_order(head, scores, b.rank_prior) + fused[self.pool_k :]
        return {"asked": asked, "expanded": fused, "pool": reranked}

    def run_many(
        self,
        questions: list[str],
        *,
        groups: frozenset[str] | None = None,
        workers: int = 4,
        on_done: Any = None,
    ) -> list[DeepResult]:
        """All questions: expansions in parallel, local search in order, judgements in parallel."""
        t0 = time.perf_counter()
        if self.expand_on:
            with ThreadPoolExecutor(workers) as ex:
                expansions: list[Expansion | None] = [
                    e for e, _ in ex.map(lambda q: expand(self.provider, q, self.expand_system), questions)
                ]
        else:
            expansions = [None] * len(questions)
        t_expand = (time.perf_counter() - t0) * 1000 / max(len(questions), 1)
        results: list[DeepResult] = []
        for q, e in zip(questions, expansions, strict=True):
            t = time.perf_counter()
            st = self.pool(q, e, groups)
            results.append(
                DeepResult(st, e, timings={"expand": t_expand, "local": (time.perf_counter() - t) * 1000})
            )
        if self.judge_on:

            def one(i: int) -> list[int]:
                head = results[i].stages["pool"][: self.pool_k]
                rows = store_rows[i]
                picks, _ = judge(
                    self.judge_provider,
                    questions[i],
                    [rows[c] for c in head],
                    self.judge_chars,
                    self.judge_system,
                )
                return picks

            store_rows = [store.fetch_chunks(self.base.con, r.stages["pool"][: self.pool_k]) for r in results]
            t = time.perf_counter()
            with ThreadPoolExecutor(workers) as ex:
                all_picks = list(ex.map(one, range(len(results))))
            t_judge = (time.perf_counter() - t) * 1000 / max(len(results), 1)
            for r, picks in zip(results, all_picks, strict=True):
                head = r.stages["pool"][: self.pool_k]
                chosen = [head[i] for i in picks]
                r.picks = picks
                r.stages["judged"] = chosen + [c for c in r.stages["pool"] if c not in chosen]
                r.timings["judge"] = t_judge
        if on_done:
            for r in results:
                on_done(r)
        return results

    def search(self, question: str, k: int = 5, groups: frozenset[str] | None = None) -> list[str]:
        """The final top `k` chunk ids for one question."""
        r = self.run_many([question], groups=groups, workers=1)[0]
        return r.stages.get("judged", r.stages["pool"])[:k]
