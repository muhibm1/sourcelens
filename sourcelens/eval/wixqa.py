"""Score SourceLens and two whole-article baselines against WixQA's own answer key.

The answer key is the benchmark's: for each question, the articles its authors say the answer
needs (`article_ids`) and the answer a support expert wrote. Three things are measured.

Code only, against `article_ids`:

- `recall@5`: the share of a question's needed articles among the first five distinct articles
  returned, averaged over questions.
- `all@5`: the share of questions with every needed article among the first five.
- `cited_needed`: the share of answers that cite at least one needed article.

Code only, against the expert's answer: token F1, the overlap measure the WixQA paper reports.

One number a model gives, kept apart: `factuality`, how many of the expert answer's facts the
generated answer states, counted by a third model that sees the question and both answers.

Systems:

- `bm25-article` and `dense-article`: the question as asked against whole articles, top five,
  the setup the paper's baselines use (keyword search, and one embedding per article).
- `local`: SourceLens passages with BM25 and dense fused, no model.
- `deep`: SourceLens deep retrieval, the model widening the search and ordering the pool.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .. import answer as ans
from .. import deep, deep_articles, store, wixqa
from ..bm25 import BM25, lexemes
from ..retrieve import Retriever, rrf
from ..vectors import VectorIndex

SYSTEMS = ("bm25-article", "dense-article", "local", "deep", "deep-articles")
ARTICLE_CHARS = 12000  # a whole article shown to the baseline answerer is cut here

FACT_SYSTEM = (
    "You compare a generated answer with a reference answer written by a support expert, for "
    "the customer question shown. List to yourself the essential facts of the reference answer: "
    "the steps, settings, limits and conditions a customer needs, not greetings or links. Then "
    "count how many of those facts the generated answer also states, in any wording, and how "
    "many it contradicts. A fact the generated answer leaves out is neither. Use only the two "
    'answers. Reply with JSON only: {"facts": n, "stated": n, "contradicted": n}.'
)

_TOKEN = re.compile(r"[a-z0-9]+")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_CITE = re.compile(r"\s*\[\d+\]")
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def tokens(text: str) -> list[str]:
    """Lowercase words and numbers of a text, Markdown link targets removed."""
    return _TOKEN.findall(_LINK.sub(r"\1", text).casefold())


def token_f1(generated: str, reference: str) -> float:
    """Token-level F1 between two answers; 0 when either is empty."""
    g, r = tokens(generated), tokens(reference)
    if not g or not r:
        return 0.0
    same = sum((Counter(g) & Counter(r)).values())
    if same == 0:
        return 0.0
    p, rec = same / len(g), same / len(r)
    return 2 * p * rec / (p + rec)


def distinct(ids: list[str]) -> list[str]:
    """The ids in order, each once."""
    out: list[str] = []
    for i in ids:
        if i not in out:
            out.append(i)
    return out


def article_recall(ranked: list[str], needed: tuple[str, ...], k: int) -> float:
    """The share of the needed articles among the first `k` ranked articles."""
    top = set(ranked[:k])
    return sum(1 for a in needed if a in top) / len(needed) if needed else 0.0


class Pending(Exception):
    """A stage queued prompts instead of getting replies; answer them, record them, run again."""


def _stop_if_pending(stage: str, *providers: ans.Provider | None) -> None:
    """Raise `Pending` when any provider queued a prompt during the stage that just ran."""
    n = sum(getattr(p, "missing", 0) for p in providers if p is not None)
    if n:
        raise Pending(f"{stage}: {n} prompts queued")


@dataclass
class Result:
    """One question under one system."""

    q: wixqa.Question
    articles: list[str]
    chunks: list[str] = field(default_factory=list)
    answer: ans.Answer | None = None
    cited_articles: list[str] = field(default_factory=list)
    factuality: dict[str, int] | None = None
    stage_articles: dict[str, list[str]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        d: dict[str, Any] = {
            "id": self.q.id,
            "needed": list(self.q.article_ids),
            "top5": self.articles[:5],
            "recall@5": article_recall(self.articles, self.q.article_ids, 5),
        }
        if self.stage_articles:
            d["stages@5"] = {
                s: article_recall(a, self.q.article_ids, 5) for s, a in self.stage_articles.items()
            }
        if self.answer is not None:
            d["answer"] = self.answer.as_dict()
            d["cited_articles"] = self.cited_articles
            d["f1"] = round(token_f1(_CITE.sub("", self.answer.text), self.q.answer), 4)
        if self.factuality is not None:
            d["factuality"] = self.factuality
        return d


class Runner:
    """Runs one system over a question set; every model call goes through the providers given."""

    def __init__(
        self,
        con: Any,
        index_root: Any,
        path_to_article: dict[str, str],
        *,
        expand: ans.Provider | None = None,
        judge: ans.Provider | None = None,
        answerer: ans.Provider | None = None,
        checker: ans.Provider | None = None,
        passages: int = 10,
        max_claims: int = 8,
        arm_k: int = 20,
        pool_k: int = 30,
        strategy: str = "heading+",
    ):
        self.con = con
        self.index_root = index_root
        self.path_to_article = path_to_article
        self.expand, self.judge, self.answerer, self.checker = expand, judge, answerer, checker
        self.passages = passages
        self.max_claims = max_claims
        self.arm_k = arm_k
        self.pool_k = pool_k
        self.strategy = strategy
        self._paths: dict[str, str] = {}

    def _article_chunks(self, paths: list[str], chars: int = ARTICLE_CHARS // 2) -> list[str]:
        """Each article's passages in page order, up to `chars` characters per article."""
        rows = self.con.execute(
            "SELECT chunk_id, path, length(text) FROM chunks WHERE strategy = %s AND path = ANY(%s) "
            "ORDER BY path, start_char",
            (self.strategy, paths),
        ).fetchall()
        by_path: dict[str, list[tuple[str, int]]] = {}
        for cid, path, n in rows:
            by_path.setdefault(path, []).append((cid, n))
        out: list[str] = []
        for p in paths:
            used = 0
            for cid, n in by_path.get(p, []):
                if used and used + n > chars:
                    break
                out.append(cid)
                used += n
        return out

    def _articles(self, chunk_ids: list[str]) -> list[str]:
        """Distinct article ids for ranked chunk ids, in rank order."""
        need = [c for c in chunk_ids if c not in self._paths]
        if need:
            rows = self.con.execute(
                "SELECT chunk_id, path FROM chunks WHERE chunk_id = ANY(%s)", (need,)
            ).fetchall()
            self._paths.update({r[0]: r[1] for r in rows})
        return distinct([self.path_to_article[self._paths[c]] for c in chunk_ids if c in self._paths])

    def retrieve(self, system: str, questions: list[wixqa.Question]) -> list[Result]:
        """Ranked chunks and articles for every question under `system`."""
        if system == "bm25-article":
            bm = BM25.from_store(self.con, "article")
            ranked = [[c for c, _ in bm.search(lexemes(self.con, q.question), 20)] for q in questions]
        elif system == "dense-article":
            from ..embed import Embedder

            vec = VectorIndex.load(self.index_root, "article")
            emb = Embedder(vec.model)
            ranked = [[c for c, _ in vec.search(emb.query(q.question), 20)] for q in questions]
        elif system == "local":
            r = Retriever(self.con, self.strategy, self.index_root)
            ranked = []
            for q in questions:
                bm = [c for c, _ in r.bm25.search(lexemes(self.con, q.question), self.arm_k)]
                dn = [c for c, _ in r.vectors.search(r.embedder.query(q.question), self.arm_k)]
                ranked.append([c for c, _ in rrf([bm, dn])])
        elif system == "deep-articles":
            if self.expand is None or self.judge is None:
                raise ValueError("deep retrieval needs the expand and judge providers")
            d = deep_articles.ArticleDeepRetriever(
                Retriever(self.con, self.strategy, self.index_root), self.expand, self.judge
            )
            for q in questions:
                deep_articles.expand(self.expand, q.question)
            _stop_if_pending("expand", self.expand)
            runs = d.run_many([q.question for q in questions])
            _stop_if_pending("judge", self.judge)
            out = []
            for q, run in zip(questions, runs, strict=True):
                final = run.stages["judged"]
                chunks = self._article_chunks(final[:5])
                res = Result(
                    q,
                    [self.path_to_article[a] for a in final],
                    chunks,
                    stage_articles={s: [self.path_to_article[a] for a in v] for s, v in run.stages.items()},
                )
                out.append(res)
            return out
        elif system == "deep":
            if self.expand is None or self.judge is None:
                raise ValueError("deep retrieval needs the expand and judge providers")
            d = deep.DeepRetriever(
                Retriever(self.con, self.strategy, self.index_root),
                self.expand,
                arm_k=self.arm_k,
                pool_k=self.pool_k,
                judge_provider=self.judge,
                expand_system=wixqa.EXPAND_SYSTEM,
                judge_system=wixqa.JUDGE_SYSTEM,
            )
            for q in questions:
                deep.expand(self.expand, q.question, wixqa.EXPAND_SYSTEM)
            _stop_if_pending("expand", self.expand)
            runs = d.run_many([q.question for q in questions])
            _stop_if_pending("judge", self.judge)
            out = []
            for q, run in zip(questions, runs, strict=True):
                final = run.stages.get("judged", run.stages["pool"])
                out.append(
                    Result(
                        q,
                        self._articles(final),
                        final,
                        stage_articles={s: self._articles(ids) for s, ids in run.stages.items()},
                    )
                )
            return out
        else:
            raise ValueError(f"unknown system {system!r}; one of {SYSTEMS}")
        return [Result(q, self._articles(ids), ids) for q, ids in zip(questions, ranked, strict=True)]

    def answer(self, system: str, results: list[Result]) -> None:
        """Write an answer for every result: quoted claims for SourceLens, plain text for a baseline."""
        if self.answerer is None:
            raise ValueError("answers need the answer provider")
        for r in results:
            if system in ("bm25-article", "dense-article"):
                rows = store.fetch_chunks(self.con, r.chunks[:5])
                docs = "\n\n".join(
                    f"Doc {i}(Title: {rows[c]['title']}) {rows[c]['text'][:ARTICLE_CHARS]}"
                    for i, c in enumerate(r.chunks[:5], start=1)
                )
                user = f"The following are given documents.\n\n{docs}\n\nQuestion: {r.q.question}"
                c = self.answerer.complete(wixqa.BASELINE_SYSTEM, user, max_tokens=1024)
                r.answer = ans.Answer(c.text.strip(), [], not c.text.strip(), c)
                r.cited_articles = []
            else:
                top = r.chunks if system == "deep-articles" else r.chunks[: self.passages]
                rows = store.fetch_chunks(self.con, top)
                shown = [rows[c] for c in top]
                r.answer = ans.answer(
                    self.answerer,
                    r.q.question,
                    shown,
                    wixqa.ANSWER_SYSTEM,
                    max_claims=self.max_claims,
                    refusal=wixqa.REFUSAL,
                )
                r.cited_articles = distinct(
                    [self.path_to_article[shown[n - 1]["path"]] for n in r.answer.citations]
                )
        _stop_if_pending("answer", self.answerer)

    def check(self, results: list[Result]) -> None:
        """Count, with the checker model, the expert answer's facts each generated answer states."""
        if self.checker is None:
            raise ValueError("the factuality count needs the checker provider")
        for r in results:
            if r.answer is None:
                continue
            if r.answer.refused:
                r.factuality = {"facts": 1, "stated": 0, "contradicted": 0}
                continue
            user = (
                f"Question: {r.q.question}\n\nReference answer:\n{r.q.answer}\n\n"
                f"Generated answer:\n{_CITE.sub('', r.answer.text)}"
            )
            c = self.checker.complete(FACT_SYSTEM, user, max_tokens=100)
            m = _JSON.search(c.text or "")
            try:
                d = json.loads(m.group(0)) if m else {}
            except json.JSONDecodeError:
                d = {}
            if all(isinstance(d.get(k), int) for k in ("facts", "stated", "contradicted")) and d["facts"] > 0:
                r.factuality = {k: d[k] for k in ("facts", "stated", "contradicted")}
        _stop_if_pending("factuality", self.checker)


def _mean(xs: list[float]) -> float:
    """The mean, 0 for an empty list."""
    return round(sum(xs) / len(xs), 4) if xs else 0.0


def summarise(results: list[Result]) -> dict[str, Any]:
    """The headline numbers for one system over one question set."""
    n = len(results)
    s: dict[str, Any] = {"questions": n}
    for k in (1, 3, 5, 10):
        s[f"recall@{k}"] = _mean([article_recall(r.articles, r.q.article_ids, k) for r in results])
    s["all@5"] = _mean([float(article_recall(r.articles, r.q.article_ids, 5) == 1.0) for r in results])
    s["any@5"] = _mean([float(article_recall(r.articles, r.q.article_ids, 5) > 0) for r in results])
    stages = results[0].stage_articles if results else {}
    if stages:
        s["stages"] = {
            st: {
                "recall@5": _mean(
                    [article_recall(r.stage_articles[st], r.q.article_ids, 5) for r in results]
                ),
                "recall@30": _mean(
                    [article_recall(r.stage_articles[st], r.q.article_ids, 30) for r in results]
                ),
            }
            for st in stages
        }
    answered = [r for r in results if r.answer is not None]
    if answered:
        s["answers"] = len(answered)
        s["refused"] = sum(1 for r in answered if r.answer.refused)
        s["f1"] = _mean([token_f1(_CITE.sub("", r.answer.text), r.q.answer) for r in answered])
        claims = [c for r in answered for c in r.answer.claims if "quote" in c]
        if claims:
            s["claims"] = len(claims)
            s["claims_verified"] = sum(1 for c in claims if c["verified"])
            s["cited_needed"] = _mean(
                [float(any(a in r.q.article_ids for a in r.cited_articles)) for r in answered]
            )
            s["cited_all_needed"] = _mean(
                [float(all(a in r.cited_articles for a in r.q.article_ids)) for r in answered]
            )
        judged = [r for r in answered if r.factuality]
        if judged:
            s["factuality_judged"] = len(judged)
            s["factuality"] = _mean([r.factuality["stated"] / r.factuality["facts"] for r in judged])
            s["contradicted_facts"] = sum(r.factuality["contradicted"] for r in judged)
    return s
