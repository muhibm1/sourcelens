"""The system's last step: every citation in an answer is checked in code before anyone sees it.

A citation survives only if the passage was actually shown in this session, the person may read
it (independent check), and the quoted words appear in that passage. Citations that fail are
removed along with their markers. An answer left with no surviving citation is replaced by the
plain "not found" reply, so the system never shows a claim it cannot point to.
"""

from __future__ import annotations

import re

NOT_FOUND = "I could not find that in the documents you can access."
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def norm(text: str) -> str:
    """Text compared loosely: quotes and dashes unified, case and runs of whitespace ignored."""
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().casefold()


def pid(ref: object) -> int | None:
    """'P123' or 123 -> 123."""
    m = re.fullmatch(r"\[?P?(\d+)\]?", str(ref).strip())
    return int(m.group(1)) if m else None


def finalize(
    answer: dict, person: str, shown: set[int], passages: dict[int, tuple[str, str, str]], access
) -> dict:
    """Keep only citations that pass every check; fall back to not found when none do."""
    good, dropped = [], []
    for c in answer.get("citations") or []:
        n = pid(c.get("passage"))
        quote = str(c.get("quote") or "")
        row = passages.get(n) if n is not None else None
        ok = (
            row is not None
            and n in shown
            and access.may_read(person, row[0], row[1])
            and len(quote.split()) >= 3
            and norm(quote) in norm(row[2])
        )
        (good if ok else dropped).append(
            {"passage": f"P{n}" if n is not None else str(c.get("passage")), "quote": quote}
        )
    text = str(answer.get("answer") or "")
    keep = {g["passage"] for g in good}
    text = re.sub(r"\[P(\d+)\]", lambda m: m.group(0) if f"P{m.group(1)}" in keep else "", text)
    not_found = bool(answer.get("not_found")) or not good
    if not_found:
        text, good = NOT_FOUND, []
    return {"answer": text.strip(), "citations": good, "not_found": not_found, "dropped": dropped}
