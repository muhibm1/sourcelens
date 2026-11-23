"""Deep retrieval that decides at the level of whole articles, for a help center.

The passage version (`deep.py`) asks a model to rank 30 passages. On a help center that loses in
two ways the practice data showed: a question that needs two articles gets one, because the
model fills its picks with several passages of the best article; and an article can be pooled and
still never shown, because 30 passages cover fewer than 30 articles. This version keeps every
local stage and changes what the model sees and is asked:

1. `expand`: one call writes a search for every part of the question (including the policy or
   "not supported" side), a plain reading of vague wording, a search for the generic action
   behind a product-specific one, and a passage phrased as the help center would answer.
2. Code searches each one with BM25 and dense over passages, and adds two article arms on the
   question as asked: dense over whole articles and BM25 over titles. Rankings become article
   rankings. Every search keeps its first few articles in the pool before the fused order fills
   the rest, so no single phrasing can push out the article another phrasing found.
3. `judge`: one call shows the pool one entry per article (title and its best passages) and asks
   for the articles a support agent would cite to answer every part, best first. Its picks go
   first; the rest keep their pooled order. It cannot add an article the search did not find.

Code still decides what counts as a hit; the model never sees the answer key.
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
from .bm25 import BM25, lexemes
from .retrieve import Retriever, rrf
from .vectors import VectorIndex

EXPAND_SYSTEM = (
    "You help search a company's help center (the Wix Help Center: articles on building and "
    "running a website with Wix, its editors (Wix Editor, Wix Studio, Editor X, ADI), domains, "
    "billing and plans, online stores, bookings, events, payments, email and marketing, plus known "
    "issues and feature requests). A customer asked the question below in their own words. Write "
    "the searches that would find every help article a support agent would need to answer it.\n"
    "Reply with JSON only, in this shape:\n"
    '{"queries": ["...", "..."], "passage": "..."}\n'
    "queries: three to five short searches (4 to 12 words each), named the way a help article "
    "title or heading would name the topic. Cover, as separate searches: each distinct thing the "
    "customer needs (for example the refund policy AND how to cancel); the policy, limitation or "
    "feature-request side when the request may not be possible; a plain reading of vague wording "
    "(for example 'shut down my site' as unpublishing); and the general editor action behind a "
    "product-specific request (deleting, moving, linking or hiding an element). Name the editor or "
    "product the customer names. passage: two or three sentences written as the help center itself "
    "would state the answer. Do not answer from knowledge of Wix; guessing the wording is enough."
)

JUDGE_SYSTEM = (
    "You choose help center articles for a customer's question. Each numbered entry is one "
    "article: its title and its passages most related to the question. Pick the articles a support "
    "agent would cite to answer the question fully: the article that gives the steps, setting, "
    "limit or policy asked about and, when the question has more than one part or the answer "
    "depends on a policy or a limitation, the article for each part. Prefer the article for the "
    "editor or product the customer names (Wix Editor, Wix Studio, Editor X, ADI, the Wix app); "
    "when none is named, prefer the Wix Editor version. An article only on the same topic ranks "
    "below one that answers. Reply with JSON only: "
    '{"articles": [n, n, ...]}, entry numbers best first, at most 6, and an empty list if none of '
    "them helps."
)

_JSON = re.compile(r"\{.*\}", re.DOTALL)
RESERVED = 3  # articles each search keeps in the pool before the fused order fills it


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


def expand(provider: ans.Provider, question: str) -> Expansion:
    """Searches for every part of the question; an unreadable reply leaves just the question."""
    c = provider.complete(EXPAND_SYSTEM, f"Question: {question}", max_tokens=500)
    d = _parse(c.text)
    queries = tuple(str(q) for q in d.get("queries", []) if isinstance(q, str))[:6]
    passage = d.get("passage", "")
    return Expansion(queries, passage if isinstance(passage, str) else "")


def to_articles(chunk_ids: list[str], path_of: dict[str, str]) -> list[str]:
    """Article paths in the order their first chunk appears."""
    out: list[str] = []
    seen: set[str] = set()
    for c in chunk_ids:
        p = path_of.get(c)
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def reserve_then_fill(per_search: list[list[str]], fused: list[str], size: int, reserved: int) -> list[str]:
    """The first `reserved` of each search, round by round, then the fused order, `size` in all."""
    out: list[str] = []
    for i in range(reserved):
        for ranking in per_search:
            if i < len(ranking) and ranking[i] not in out:
                out.append(ranking[i])
    for a in fused:
        if len(out) >= size:
            break
        if a not in out:
            out.append(a)
    return out[:size]


def format_entries(entries: list[tuple[str, str, list[str]]], chars: int) -> str:
    """Numbered articles: title, then each passage cut to `chars` characters."""
    parts = []
    for i, (path, title, texts) in enumerate(entries, start=1):
        name = path.rsplit("/", 1)[-1].removesuffix(".md")
        body = "\n".join(
            "- " + (t if len(t) <= chars else t[:chars] + " ...")
            for t in (" ".join(x.split()) for x in texts)
        )
        parts.append(f"[{i}] {title} ({name})\n{body}")
    return "\n\n".join(parts)


def judge(
    provider: ans.Provider, question: str, entries: list[tuple[str, str, list[str]]], chars: int
) -> list[int]:
    """Zero-based entries the model picked, best first, valid and distinct only."""
    user = f"Question: {question}\n\nArticles:\n\n{format_entries(entries, chars)}"
    c = provider.complete(JUDGE_SYSTEM, user, max_tokens=200)
    picks: list[int] = []
    for n in _parse(c.text).get("articles", []) or []:
        if isinstance(n, int) and 1 <= n <= len(entries) and n - 1 not in picks:
            picks.append(n - 1)
    return picks


@dataclass
class ArticleResult:
    """Every stage's article ranking for one question, the chunks behind each article, the picks."""

    stages: dict[str, list[str]]
    best_chunks: dict[str, list[str]]
    expansion: Expansion | None = None
    picks: list[int] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


class ArticleDeepRetriever:
    """Passage arms per search, two article arms, an article pool, a model choosing articles."""

    def __init__(
        self,
        base: Retriever,
        expander: ans.Provider,
        judger: ans.Provider,
        *,
        article_strategy: str = "article",
        arm_k: int = 30,
        pool_size: int = 35,
        passages_per_article: int = 2,
        judge_chars: int = 700,
        reserved: int = RESERVED,
    ):
        self.base = base
        self.expander = expander
        self.judger = judger
        self.arm_k = arm_k
        self.pool_size = pool_size
        self.passages_per_article = passages_per_article
        self.judge_chars = judge_chars
        self.reserved = reserved
        con = base.con
        rows = con.execute(
            "SELECT chunk_id, path FROM chunks WHERE strategy = %s", (base.strategy,)
        ).fetchall()
        self.path_of = {r[0]: r[1] for r in rows}
        arts = con.execute(
            "SELECT chunk_id, path, title FROM chunks WHERE strategy = %s", (article_strategy,)
        ).fetchall()
        self.article_path = {r[0]: r[1] for r in arts}
        self.title = {r[1]: r[2] for r in arts}
        self.article_vectors = VectorIndex.load(base.vectors_root, article_strategy)
        self.titles = BM25.from_store(con, article_strategy, column="title")

    def _passage_arms(self, query: str) -> list[list[str]]:
        """BM25 and dense passage rankings for one search."""
        b = self.base
        bm = [c for c, _ in b.bm25.search(lexemes(b.con, query), self.arm_k)]
        dn = [c for c, _ in b.vectors.search(b.embedder.query(query), self.arm_k)]
        return [bm, dn]

    def pool(self, question: str, expansion: Expansion | None) -> ArticleResult:
        """The local stages for one question, as article rankings, and the chunks behind each."""
        b = self.base
        searches = expansion.all(question) if expansion else [question]
        passage_rankings: list[list[str]] = []
        per_search: list[list[str]] = []
        for q in searches:
            arms = self._passage_arms(q)
            passage_rankings.extend(arms)
            per_search.append(to_articles([c for c, _ in rrf(arms)], self.path_of))
        q_vec = b.embedder.query(question)
        art_dense = [self.article_path[c] for c, _ in self.article_vectors.search(q_vec, self.arm_k)]
        art_title = [
            self.article_path[c] for c, _ in self.titles.search(lexemes(b.con, question), self.arm_k)
        ]
        fused_chunks = [c for c, _ in rrf(passage_rankings)]
        passage_articles = to_articles(fused_chunks, self.path_of)
        asked = to_articles([c for c, _ in rrf(passage_rankings[:2])], self.path_of)
        fused = [a for a, _ in rrf([passage_articles, art_dense, art_title])]
        pooled = reserve_then_fill([*per_search, art_dense], fused, self.pool_size, self.reserved)
        best: dict[str, list[str]] = {}
        for c in fused_chunks:
            p = self.path_of.get(c)
            if p and len(best.setdefault(p, [])) < self.passages_per_article:
                best[p].append(c)
        stages = {
            "asked": asked,
            "expanded": passage_articles,
            "article_dense": art_dense,
            "fused": fused,
            "pool": pooled + [a for a in fused if a not in pooled],
        }
        return ArticleResult(stages, best, expansion)

    def entries(self, r: ArticleResult) -> list[tuple[str, str, list[str]]]:
        """(path, title, passage texts) for each pooled article, best passages first."""
        head = r.stages["pool"][: self.pool_size]
        ids = [c for a in head for c in r.best_chunks.get(a, [])]
        rows = store.fetch_chunks(self.base.con, ids)
        out = []
        for a in head:
            texts = [rows[c]["text"] for c in r.best_chunks.get(a, []) if c in rows]
            if not texts:
                art = store.fetch_chunks(
                    self.base.con, [k for k, p in self.article_path.items() if p == a][:1]
                )
                texts = [v["text"] for v in art.values()]
            out.append((a, self.title.get(a, ""), texts))
        return out

    def run_many(self, questions: list[str], *, workers: int = 4) -> list[ArticleResult]:
        """All questions: expansions, local pools, then judgements."""
        t0 = time.perf_counter()
        with ThreadPoolExecutor(workers) as ex:
            expansions = list(ex.map(lambda q: expand(self.expander, q), questions))
        t_expand = (time.perf_counter() - t0) * 1000 / max(len(questions), 1)
        results = []
        for q, e in zip(questions, expansions, strict=True):
            t = time.perf_counter()
            r = self.pool(q, e)
            r.timings = {"expand": t_expand, "local": (time.perf_counter() - t) * 1000}
            results.append(r)
        all_entries = [self.entries(r) for r in results]
        with ThreadPoolExecutor(workers) as ex:
            all_picks = list(
                ex.map(
                    lambda i: judge(self.judger, questions[i], all_entries[i], self.judge_chars),
                    range(len(results)),
                )
            )
        for r, ents, picks in zip(results, all_entries, all_picks, strict=True):
            chosen = [ents[i][0] for i in picks]
            r.picks = picks
            r.stages["judged"] = chosen + [a for a in r.stages["pool"] if a not in chosen]
        return results
