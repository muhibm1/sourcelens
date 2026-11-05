"""The hand-written question set and the rule that says whether a chunk answers one.

Gold items are chunking-agnostic on purpose: an answer is a handbook `path` plus an `anchor`,
a short quote that must appear in the chunk's text. Any strategy's chunk that holds the quote
counts, so the three chunkers are judged against the same set. `kind` is `lookup` (one passage),
`multi` (two or more passages, all needed), `temporal` (the answer depends on a date or a change)
or `trap` (the handbook does not answer it; the right output is a refusal, and retrieval is not
scored on it). Files are JSON Lines under `gold/`; `dev.jsonl` steers work, `heldout.jsonl` is
scored only when a version is frozen and is pinned by `heldout.sha256`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

KINDS = ("lookup", "multi", "temporal", "trap")
_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class GoldAnswer:
    """Where one supporting passage lives."""

    path: str
    anchor: str


@dataclass(frozen=True)
class GoldItem:
    """One question, its kind, and the passages that support the answer."""

    id: str
    question: str
    kind: str
    answers: tuple[GoldAnswer, ...]
    note: str = ""

    def matches(self, path: str, text: str) -> list[int]:
        """Indexes of the answers this chunk satisfies (same path and the anchor quoted in it)."""
        norm = _norm(text)
        return [i for i, a in enumerate(self.answers) if a.path == path and _norm(a.anchor) in norm]


def _norm(s: str) -> str:
    """Collapse whitespace and case so a quote survives chunk boundaries and formatting."""
    return _WS.sub(" ", s).strip().casefold()


def load(path: Path) -> list[GoldItem]:
    """Read a JSON Lines gold file, validating every item."""
    items: list[GoldItem] = []
    seen: set[str] = set()
    for n, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["kind"] not in KINDS:
            raise ValueError(f"{path}:{n}: kind {d['kind']!r} not in {KINDS}")
        if d["id"] in seen:
            raise ValueError(f"{path}:{n}: duplicate id {d['id']}")
        seen.add(d["id"])
        answers = tuple(GoldAnswer(a["path"], a["anchor"]) for a in d.get("answers", []))
        if d["kind"] == "trap" and answers:
            raise ValueError(f"{path}:{n}: a trap has no answers")
        if d["kind"] != "trap" and not answers:
            raise ValueError(f"{path}:{n}: {d['kind']} needs at least one answer")
        if d["kind"] == "multi" and len(answers) < 2:
            raise ValueError(f"{path}:{n}: multi needs two or more answers")
        items.append(GoldItem(d["id"], d["question"], d["kind"], answers, d.get("note", "")))
    return items


def sha256(path: Path) -> str:
    """Hex digest of a gold file, for pinning the held-out split."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_anchors(items: list[GoldItem], corpus_root: Path) -> list[str]:
    """Anchors that do not appear in their file at this corpus commit; empty means the set is sound."""
    from ..chunking import clean

    problems: list[str] = []
    cache: dict[str, str] = {}
    for item in items:
        for a in item.answers:
            if a.path not in cache:
                f = corpus_root / a.path
                cache[a.path] = _norm(clean(f.read_text())[1]) if f.exists() else ""
            if not cache[a.path]:
                problems.append(f"{item.id}: file missing {a.path}")
            elif _norm(a.anchor) not in cache[a.path]:
                problems.append(f"{item.id}: anchor not found in {a.path}: {a.anchor[:60]!r}")
    return problems
