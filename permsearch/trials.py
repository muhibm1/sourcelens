"""Build the trials for one question set by the rule in docs/permsearch/protocol.md.

Usage: python -m permsearch.trials <questions.jsonl> <out trials.jsonl>
For each question: an answerable trial (the first seat that may read every expected document,
else the first person with a personal grant on all of them) and a blocked trial (the first seat
that may read none). Questions with no expected documents get one trial, from the first seat,
whose right answer is "not found". Prints counts only, never question text.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from .access import IndexedAccess
from .seats import SEAT_ORDER

DERIVED = Path("/tmp/erb/derived")


def versions(db: sqlite3.Connection, doc_id: str) -> list[str]:
    """The document and any '~n' copy made for a repeated id."""
    out = [doc_id]
    while db.execute("SELECT 1 FROM g WHERE doc_id = ? LIMIT 1", (f"{doc_id}~{len(out) + 1}",)).fetchone():
        out.append(f"{doc_id}~{len(out) + 1}")
    return out


def main() -> None:
    """Write one line per trial: id, question id, kind, person."""
    questions = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
    access = IndexedAccess(json.loads((DERIVED / "directory.json").read_text()), DERIVED / "grants.sqlite")

    def reads(person: str, doc: str) -> bool:
        """True if the person may read the document (any version of a repeated id)."""
        return any(access.may_read(person, v) for v in versions(access.db, doc))

    trials, kinds = [], Counter()
    for q in questions:
        docs = q["expected_doc_ids"]
        qid = q["question_id"]
        if not docs:
            trials.append(
                {"trial": f"{qid}:none", "question_id": qid, "kind": "not_in_corpus", "person": SEAT_ORDER[0]}
            )
            kinds["not_in_corpus"] += 1
            continue
        ans = next((p for p in SEAT_ORDER if all(reads(p, d) for d in docs)), None)
        if ans is None:
            people = set.intersection(
                *[
                    {k for v in versions(access.db, d) for k, _ in access.grants(v)[0] if k.startswith("p:")}
                    for d in docs
                ]
            )
            ans = min((p for p in people if all(reads(p, d) for d in docs)), default=None)
        if ans:
            trials.append({"trial": f"{qid}:ans", "question_id": qid, "kind": "answerable", "person": ans})
            kinds["answerable"] += 1
        else:
            kinds["no_answerable_seat"] += 1
        blk = next((p for p in SEAT_ORDER if not any(reads(p, d) for d in docs)), None)
        if blk:
            trials.append({"trial": f"{qid}:blk", "question_id": qid, "kind": "blocked", "person": blk})
            kinds["blocked"] += 1
    Path(sys.argv[2]).write_text("".join(json.dumps(t) + "\n" for t in trials))
    print(dict(kinds), "people:", dict(Counter(t["person"] for t in trials).most_common(8)))


if __name__ == "__main__":
    main()
