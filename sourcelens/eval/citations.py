"""Whether each citation in an answer supports the sentence it follows, checked by a second model.

The code-only score (`citation_precision` in `answers.py`) counts a citation as correct only when
the cited passage holds the one gold anchor for the question. An answer that cites the gold
passage and a second passage that also states part of the answer scores 0.5 there, however true
the second citation is. This module measures the other thing: for every citation, does the cited
passage state the claim it is attached to?

It is the one score in SourceLens that a model gives, so it is kept apart from the code-only
numbers and reported beside them, never instead of them. The checker is a different model from
the one that wrote the answer, sees only the claim and the passage (not the question, the gold
set or the other passages), and answers yes or no per pair.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .. import answer as ans

CHECK_SYSTEM = (
    "You check citations. You get numbered pairs, each a claim from an answer and the passage it "
    "cites. For each pair decide whether the passage itself states the claim, or the part of the "
    "claim that the citation is attached to: when a claim cites several passages, each passage "
    "only needs to state its own part. Paraphrase counts; a passage on the same topic that "
    "does not state the claim does not. Use only the passage, never outside knowledge. Reply with "
    'JSON only: {"supported": [true, false, ...]}, one value per pair, in order.'
)

_CITE = re.compile(r"\[(\d+)\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_JSON = re.compile(r"\{.*\}", re.DOTALL)


def claims(text: str) -> list[tuple[int, str]]:
    """(passage number, claim) for every citation; the claim is the sentence the citation is in."""
    out: list[tuple[int, str]] = []
    seen: set[tuple[int, str]] = set()
    for sentence in _SENTENCE.split(text.strip()):
        clean = _CITE.sub("", sentence).strip()
        for m in _CITE.finditer(sentence):
            pair = (int(m.group(1)), clean)
            if pair not in seen:
                seen.add(pair)
                out.append(pair)
    return out


@dataclass
class Checked:
    """One answer's citations and the checker's verdict on each."""

    id: str
    pairs: list[tuple[int, str]]
    supported: list[bool | None]

    def as_dict(self) -> dict[str, Any]:
        """Plain data for the report."""
        return {
            "id": self.id,
            "pairs": [
                {"n": n, "claim": c, "supported": s}
                for (n, c), s in zip(self.pairs, self.supported, strict=True)
            ],
        }


def check(
    provider: ans.Provider, pairs: list[tuple[int, str]], passages: dict[int, str], chars: int = 8000
) -> list[bool | None]:
    """One call for an answer's pairs; None where the reply gave no readable verdict."""
    if not pairs:
        return []
    parts = []
    for i, (n, claim) in enumerate(pairs, start=1):
        body = " ".join(passages.get(n, "").split())[:chars]
        parts.append(f"Pair {i}\nClaim: {claim}\nPassage: {body}")
    c = provider.complete(CHECK_SYSTEM, "\n\n".join(parts), max_tokens=200)
    m = _JSON.search(c.text or "")
    verdicts: list[Any] = []
    if m:
        try:
            verdicts = json.loads(m.group(0)).get("supported", []) or []
        except (json.JSONDecodeError, AttributeError):
            verdicts = []
    out: list[bool | None] = []
    for i in range(len(pairs)):
        v = verdicts[i] if i < len(verdicts) else None
        out.append(v if isinstance(v, bool) else None)
    return out


def run(
    per_question: list[dict[str, Any]],
    text_of: dict[str, str],
    provider: ans.Provider,
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Check every answered, non-refused question in an answer report; `text_of` maps chunk id to text."""
    todo = [q for q in per_question if not q["answer"]["refused"] and q.get("shown")]

    def one(q: dict[str, Any]) -> Checked:
        pairs = [(n, c) for n, c in claims(q["answer"]["text"]) if 1 <= n <= len(q["shown"])]
        passages = {n: text_of[q["shown"][n - 1]] for n, _ in pairs}
        return Checked(q["id"], pairs, check(provider, pairs, passages))

    with ThreadPoolExecutor(workers) as ex:
        checked = list(ex.map(one, todo))
    verdicts = [s for c in checked for s in c.supported]
    known = [s for s in verdicts if s is not None]
    all_ok = [c for c in checked if c.supported and all(s is True for s in c.supported)]
    return {
        "answers_checked": len(checked),
        "citations": len(verdicts),
        "unreadable": len(verdicts) - len(known),
        "supported_share": round(sum(known) / len(known), 3) if known else None,
        "answers_fully_supported": len(all_ok),
        "answers_fully_supported_share": round(len(all_ok) / len(checked), 3) if checked else None,
        "per_answer": [c.as_dict() for c in checked],
    }


def prune(provider: ans.Provider, a: ans.Answer, rows: list[dict[str, Any]]) -> ans.Answer:
    """Drop each citation the checker says does not support its sentence; the text loses that mark.

    A citation survives in a sentence when the check says yes or gives no verdict. The answer's
    citation list keeps only numbers still present somewhere in the text.
    """
    if a.refused or not a.citations:
        return a
    pairs = [(n, c) for n, c in claims(a.text) if 1 <= n <= len(rows)]
    verdicts = check(provider, pairs, {n: rows[n - 1]["text"] for n, _ in pairs})
    drop = {(n, c) for (n, c), v in zip(pairs, verdicts, strict=True) if v is False}
    if not drop:
        return a
    out = []
    for sentence in _SENTENCE.split(a.text.strip()):
        clean = _CITE.sub("", sentence).strip()
        out.append(_CITE.sub(lambda m, c=clean: "" if (int(m.group(1)), c) in drop else m.group(0), sentence))
    text = " ".join(out)
    cites = [n for n in a.citations if f"[{n}]" in text]
    return ans.Answer(text, cites, a.refused, a.completion)
