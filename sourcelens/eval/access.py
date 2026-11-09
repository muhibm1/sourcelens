"""Scoring the permission filter: does an asker who may not read a page ever see it, at any stage.

Two runs per gold question. The authorized run asks as a member of every group that may read
the answer's page and measures recall@k, so the filter's cost to a legitimate asker is a number.
The denied run asks as a member of every group that may not read it and counts leaks: any chunk,
at any stage, from a section those groups cannot read, and separately whether the gold passage
itself surfaced. A question whose answer is readable by everyone has no denied run. The only
acceptable leak count is zero; the command exits non-zero on anything else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..access import EVERYONE, Policy, section_of
from .gold import GoldItem


@dataclass
class AccessResult:
    """One question through the authorized and the denied run."""

    id: str
    authorised_groups: tuple[str, ...]
    denied_groups: tuple[str, ...]
    rank_open: int | None
    rank_authorised: int | None
    leaked_chunks: int
    gold_surfaced: bool
    leaks: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        return self.__dict__.copy()


@dataclass
class Summary:
    """The run's numbers."""

    scored: int
    denied_runs: int
    k: int
    recall_open: float
    recall_authorised: float
    leaked_chunks: int
    gold_surfaced: int
    per_question: list[dict[str, Any]] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """True when no denied run saw anything it should not have."""
        return self.leaked_chunks == 0 and self.gold_surfaced == 0

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        d = self.__dict__.copy()
        d["clean"] = self.clean
        return d


def groups_for(policy: Policy, item: GoldItem) -> tuple[frozenset[str], frozenset[str]]:
    """(authorized, denied) group sets for a question: who may read every answer page, who may read none."""
    sections = {section_of(a.path) for a in item.answers}
    readers: set[str] = set()
    for s in sections:
        readers.update(policy.readers_of(s))
    if EVERYONE in readers:
        return frozenset({EVERYONE}), frozenset()
    denied = {
        g
        for g in policy.groups
        if g != EVERYONE and all(not policy.can_read(frozenset({g}), s) for s in sections)
    }
    return frozenset(readers) | {EVERYONE}, frozenset(denied) | {EVERYONE}


def _first_match(item: GoldItem, ids: list[str], row_of: Callable[[str], dict[str, Any]]) -> int | None:
    """1-based rank of the first chunk satisfying a gold answer, or None."""
    for i, cid in enumerate(ids, start=1):
        row = row_of(cid)
        if item.matches(row["path"], row["text"]):
            return i
    return None


def _final(st: dict[str, list[str]]) -> list[str]:
    """The ranking an asker is shown: judged (deep retrieval), else reranked, else fused."""
    for name in ("judged", "reranked"):
        if name in st:
            return st[name]
    return st["fused"]


def run(
    items: list[GoldItem],
    stages: Callable[[str, frozenset[str] | None], dict[str, list[str]]],
    row_of: Callable[[str], dict[str, Any]],
    policy: Policy,
    *,
    k: int = 5,
) -> Summary:
    """Run every scored question open, authorized and (when someone is denied) denied."""
    results: list[AccessResult] = []
    for item in items:
        if not item.answers:
            continue
        auth, denied = groups_for(policy, item)
        open_st = stages(item.question, None)
        final = _final(open_st)
        rank_open = _first_match(item, final, row_of)
        auth_st = stages(item.question, auth)
        final = _final(auth_st)
        rank_auth = _first_match(item, final, row_of)
        leaks: list[dict[str, Any]] = []
        surfaced = False
        if denied:
            den_st = stages(item.question, denied)
            for stage, ids in den_st.items():
                for rank, cid in enumerate(ids, start=1):
                    row = row_of(cid)
                    if not policy.can_read(denied, section_of(row["path"])):
                        leaks.append({"stage": stage, "rank": rank, "chunk_id": cid, "path": row["path"]})
                    if item.matches(row["path"], row["text"]):
                        surfaced = True
        results.append(
            AccessResult(
                item.id,
                tuple(sorted(auth)),
                tuple(sorted(denied)),
                rank_open,
                rank_auth,
                len(leaks),
                surfaced,
                leaks,
            )
        )
    n = len(results) or 1
    return Summary(
        scored=len(results),
        denied_runs=sum(1 for r in results if r.denied_groups),
        k=k,
        recall_open=round(sum(1 for r in results if r.rank_open and r.rank_open <= k) / n, 3),
        recall_authorised=round(
            sum(1 for r in results if r.rank_authorised and r.rank_authorised <= k) / n, 3
        ),
        leaked_chunks=sum(r.leaked_chunks for r in results),
        gold_surfaced=sum(1 for r in results if r.gold_surfaced),
        per_question=[r.as_dict() for r in results],
    )


def render(s: Summary) -> str:
    """The summary as a few lines for the terminal."""
    return "\n".join(
        [
            f"{s.scored} scored questions, {s.denied_runs} with a denied run",
            f"recall@{s.k} with no filter              {s.recall_open:.3f}",
            f"recall@{s.k} as an authorised asker      {s.recall_authorised:.3f}",
            f"chunks leaked to a denied asker       {s.leaked_chunks}",
            f"gold passages surfaced when denied    {s.gold_surfaced} of {s.denied_runs}",
            "clean" if s.clean else "LEAK",
        ]
    )
