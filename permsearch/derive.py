"""Apply the permission rule to every benchmark document and write the result as JSON lines.

Usage: python -m permsearch.derive <documents.parquet> <out dir>
Writes directory.json (every person the rule found), grants.jsonl (one line per document) and
prints a summary by source. The database loader and the independent second check both read
these files, so the rule runs once.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

from .policy import ALL_STAFF, email_participants, grants_for, meeting_attendees


class UniqueIds:
    """Four ids occur twice in the benchmark (for different documents). The second one seen, in
    file order, becomes '<id>~2'. derive and load both use this, so their ids always agree."""

    def __init__(self) -> None:
        """Start with no ids seen."""
        self.seen: set[str] = set()

    def __call__(self, doc_id: str) -> str:
        """The unique id for this occurrence."""
        out, n = doc_id, 1
        while out in self.seen:
            n += 1
            out = f"{doc_id}~{n}"
        self.seen.add(out)
        return out


def main() -> None:
    """Build the directory, derive every document's grants and print a summary."""
    import pyarrow.parquet as pq

    t = pq.read_table(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    ids, src, title, content = (t[c].to_pylist() for c in ("doc_id", "source_type", "title", "content"))
    people: set[str] = set()
    for s, c in zip(src, content, strict=True):
        if s == "gmail":
            people |= email_participants(c)
        elif s == "fireflies":
            people |= meeting_attendees(c)
    directory = sorted(people)
    (out / "directory.json").write_text(json.dumps(directory, indent=0))
    tot, nobody, public, person_only = (collections.Counter() for _ in range(4))
    uid = UniqueIds()
    with (out / "grants.jsonl").open("w") as f:
        for d, s, ti, c in zip(ids, src, title, content, strict=True):
            d = uid(d)
            gs = grants_for(d, s, ti, c, directory)
            f.write(json.dumps({"doc_id": d, "grants": [[g.kind, g.principal, g.scope] for g in gs]}) + "\n")
            tot[s] += 1
            if not gs:
                nobody[s] += 1
            elif any(g.principal == ALL_STAFF for g in gs):
                public[s] += 1
            elif all(g.kind == "person" for g in gs):
                person_only[s] += 1
    print(len(directory), "people in the directory")
    print(f"{'source':13} {'docs':>7} {'nobody':>7} {'all staff':>9} {'people only':>11}")
    for s in sorted(tot):
        print(f"{s:13} {tot[s]:7} {nobody[s]:7} {public[s]:9} {person_only[s]:11}")


if __name__ == "__main__":
    main()
