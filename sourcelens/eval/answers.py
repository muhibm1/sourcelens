"""Scoring the model step: did rewriting help retrieval, did the answer cite the right passage, did it refuse.

Retrieval metrics here reuse the gold anchors, so a cited passage counts as correct only when it
quotes the gold answer. No model judges another model: every number in this module is computed by
code from the gold set.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .. import answer as ans
from ..retrieve import interleave
from .gold import GoldItem


@dataclass
class QuestionResult:
    """One question through rewrite, retrieval and answer."""

    id: str
    kind: str
    question: str
    rewritten: str | None
    rank_original: int | None
    rank_rewritten: int | None
    answer: ans.Answer
    cited_correct: list[int]
    cited_wrong: list[int]
    shown: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        return {
            "id": self.id,
            "kind": self.kind,
            "rewritten": self.rewritten,
            "rank_original": self.rank_original,
            "rank_rewritten": self.rank_rewritten,
            "answer": self.answer.as_dict(),
            "cited_correct": self.cited_correct,
            "cited_wrong": self.cited_wrong,
            "shown": self.shown,
        }


@dataclass
class Summary:
    """The run's numbers."""

    scored: int
    traps: int
    k: int
    recall_original: float
    recall_rewritten: float | None
    answered_with_correct_citation: float
    citation_precision: float | None
    false_refusals: int
    trap_refusals: int
    ledger: dict[str, Any]
    refused_gold_missing: int = 0
    answered_gold_missing: int = 0
    per_question: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        return self.__dict__.copy()


def _best_rank(item: GoldItem, ids: list[str], row_of: Callable[[str], dict[str, Any]]) -> int | None:
    """1-based rank of the first chunk that satisfies any gold answer, or None."""
    for i, cid in enumerate(ids, start=1):
        row = row_of(cid)
        if item.matches(row["path"], row["text"]):
            return i
    return None


def run(
    items: list[GoldItem],
    retrieve: Callable[[str], list[dict[str, Any]]],
    provider: ans.Provider,
    *,
    k: int = 5,
    rewrite_step: bool = True,
    on_question: Callable[[QuestionResult], None] | None = None,
    combine: bool = False,
    answer_system: str = ans.ANSWER_SYSTEM,
    prune_with: ans.Provider | None = None,
) -> Summary:
    """Run every gold question; `retrieve` returns the top rows (with chunk_id, path, text) for a query.

    With `combine`, the rows for the original and the rewritten question are interleaved rank by
    rank instead of the rewrite replacing the original, so a rewrite can add passages but not
    push out the ones the asker's own words found.
    """
    ledger = ans.Ledger(provider.model, billed=getattr(provider, "billed", True))
    results: list[QuestionResult] = []
    for item in items:
        rows = retrieve(item.question)
        row_of = {r["chunk_id"]: r for r in rows}.__getitem__
        rank_orig = _best_rank(item, [r["chunk_id"] for r in rows], row_of) if item.answers else None
        rewritten, rank_rw = None, None
        if rewrite_step:
            rewritten, c = ans.rewrite(provider, item.question)
            ledger.add(c)
            rw_rows = retrieve(rewritten)
            if combine:
                by_id = {r["chunk_id"]: r for r in rows + rw_rows}
                ids = interleave([[r["chunk_id"] for r in rows], [r["chunk_id"] for r in rw_rows]])
                rows = [by_id[c] for c in ids]
            else:
                rows = rw_rows
            row_of = {r["chunk_id"]: r for r in rows}.__getitem__
            rank_rw = _best_rank(item, [r["chunk_id"] for r in rows], row_of) if item.answers else None
        a = ans.answer(provider, item.question, rows[:k], answer_system)
        if a.completion:
            ledger.add(a.completion)
        if prune_with is not None:
            from .citations import prune

            a = prune(prune_with, a, rows[:k])
        correct = [n for n in a.citations if item.matches(rows[n - 1]["path"], rows[n - 1]["text"])]
        wrong = [n for n in a.citations if n not in correct]
        qr = QuestionResult(
            item.id,
            item.kind,
            item.question,
            rewritten,
            rank_orig,
            rank_rw,
            a,
            correct,
            wrong,
            [r["chunk_id"] for r in rows[:k]],
        )
        results.append(qr)
        if on_question:
            on_question(qr)
    return summarise(results, k, ledger, rewrite_step)


def _shown(r: QuestionResult, k: int, rewrite_step: bool) -> bool:
    """Whether a gold passage was among the k passages the model was shown."""
    rank = r.rank_rewritten if rewrite_step else r.rank_original
    return rank is not None and rank <= k


def summarise(results: list[QuestionResult], k: int, ledger: ans.Ledger, rewrite_step: bool) -> Summary:
    """Aggregate per-question results."""
    scored = [r for r in results if r.kind != "trap"]
    traps = [r for r in results if r.kind == "trap"]
    n = len(scored) or 1
    cited_total = sum(len(r.answer.citations) for r in scored)
    cited_correct = sum(len(r.cited_correct) for r in scored)
    return Summary(
        scored=len(scored),
        traps=len(traps),
        k=k,
        recall_original=round(sum(1 for r in scored if r.rank_original and r.rank_original <= k) / n, 3),
        recall_rewritten=(
            round(sum(1 for r in scored if r.rank_rewritten and r.rank_rewritten <= k) / n, 3)
            if rewrite_step
            else None
        ),
        answered_with_correct_citation=round(
            sum(1 for r in scored if r.cited_correct and not r.answer.refused) / n, 3
        ),
        citation_precision=round(cited_correct / cited_total, 3) if cited_total else None,
        false_refusals=sum(1 for r in scored if r.answer.refused and _shown(r, k, rewrite_step)),
        refused_gold_missing=sum(1 for r in scored if r.answer.refused and not _shown(r, k, rewrite_step)),
        answered_gold_missing=sum(
            1 for r in scored if not r.answer.refused and not _shown(r, k, rewrite_step)
        ),
        trap_refusals=sum(1 for r in traps if r.answer.refused),
        ledger=ledger.as_dict(),
        per_question=[r.as_dict() for r in results],
    )


def render(s: Summary) -> str:
    """The summary as a few lines for the terminal."""
    lines = [
        f"{s.scored} scored questions, {s.traps} traps; top {s.k} passages shown to the model",
        f"recall@{s.k} of the original question   {s.recall_original:.3f}",
    ]
    if s.recall_rewritten is not None:
        lines.append(f"recall@{s.k} of the rewritten question  {s.recall_rewritten:.3f}")
    lines += [
        f"answered with a correct citation     {s.answered_with_correct_citation:.3f}",
        "citation precision                   "
        + (f"{s.citation_precision:.3f}" if s.citation_precision is not None else "n/a"),
        f"refused with the gold passage shown  {s.false_refusals} of {s.scored}",
        f"gold passage not shown: refused {s.refused_gold_missing}, answered anyway "
        f"{s.answered_gold_missing}",
        f"refusals on traps                    {s.trap_refusals} of {s.traps}",
        "model calls {calls} (+{cached} replayed), {input_tokens} in / {output_tokens} out, "
        "${dollars:.4f}".format(**s.ledger),
    ]
    return "\n".join(lines)
