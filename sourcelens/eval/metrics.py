"""Retrieval metrics per stage, so a report can say where the answer was lost.

For each scored question and each stage (full-text, dense, fused, reranked):

- recall@k: 1 if any gold passage is in the top k, else 0; averaged over questions.
- coverage@k: the share of a question's gold passages found in the top k (equals recall for a
  one-passage question; lower for `multi` questions until every passage is present).
- MRR@10: 1 / rank of the first gold passage within the top 10, else 0; averaged.
- first_gold_rank: where the first gold passage sits in the whole stage list, or None if absent.

Traps are excluded from these averages and counted separately.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .gold import GoldItem

KS = (1, 3, 5, 10, 20)


@dataclass
class QuestionResult:
    """Per stage, the ranks (1-based) at which each gold answer first appears."""

    item: GoldItem
    gold_ranks: dict[str, list[int | None]] = field(default_factory=dict)

    def first(self, stage: str) -> int | None:
        """Rank of the earliest gold passage in a stage, or None."""
        ranks = [r for r in self.gold_ranks.get(stage, []) if r is not None]
        return min(ranks) if ranks else None


def score_question(
    item: GoldItem, stages: Mapping[str, list[str]], chunk_of: Callable[[str], Mapping[str, Any]]
) -> QuestionResult:
    """Locate each gold answer in each stage's ranking."""
    res = QuestionResult(item)
    for stage, ids in stages.items():
        found: list[int | None] = [None] * len(item.answers)
        for rank, cid in enumerate(ids, start=1):
            row = chunk_of(cid)
            for i in item.matches(row["path"], row["text"]):
                if found[i] is None:
                    found[i] = rank
        res.gold_ranks[stage] = found
    return res


def summarise(results: list[QuestionResult], stages: tuple[str, ...]) -> dict[str, Any]:
    """Aggregate recall@k, coverage@k and MRR@10 per stage over the scored (non-trap) questions."""
    scored = [r for r in results if r.item.kind != "trap"]
    n = len(scored)
    out: dict[str, Any] = {"questions": n, "traps": len(results) - n, "stages": {}}
    for stage in stages:
        row: dict[str, Any] = {}
        for k in KS:
            hit = cov = 0.0
            for r in scored:
                ranks = r.gold_ranks.get(stage, [])
                inside = [x for x in ranks if x is not None and x <= k]
                hit += 1.0 if inside else 0.0
                cov += len(inside) / len(ranks) if ranks else 0.0
            row[f"recall@{k}"] = round(hit / n, 4) if n else 0.0
            row[f"coverage@{k}"] = round(cov / n, 4) if n else 0.0
        mrr = 0.0
        for r in scored:
            f = r.first(stage)
            if f is not None and f <= 10:
                mrr += 1.0 / f
        row["mrr@10"] = round(mrr / n, 4) if n else 0.0
        row["missed"] = sorted(r.item.id for r in scored if r.first(stage) is None)
        out["stages"][stage] = row
    return out


def by_kind(results: list[QuestionResult], stage: str, k: int = 5) -> dict[str, dict[str, Any]]:
    """recall@k of one stage split by question kind."""
    out: dict[str, dict[str, Any]] = {}
    for r in results:
        if r.item.kind == "trap":
            continue
        d = out.setdefault(r.item.kind, {"n": 0, "hit": 0})
        d["n"] += 1
        f = r.first(stage)
        d["hit"] += 1 if f is not None and f <= k else 0
    for d in out.values():
        d[f"recall@{k}"] = round(d["hit"] / d["n"], 4) if d["n"] else 0.0
    return out
