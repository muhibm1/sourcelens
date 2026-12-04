"""Load the benchmark, its derived grants, the group tree and the test seats into the database.

Usage: python -m permsearch.load <documents.parquet> <derived dir> <postgres url>
Run after schema.sql, as a role that owns the ps schema or a superuser. Streams the documents in
batches so the 1.4 GB file never sits in memory whole. Reads grants.jsonl in the same order
derive.py wrote it and stops if the two ever disagree.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .chunk import chunk
from .derive import UniqueIds
from .policy import GROUP_TREE, all_groups, passage_level
from .seats import SEATS, check_seats, team_of

BATCH = 5000


def principal_key(kind: str, principal: str) -> str:
    """The database key for a grant's principal: 'g:<group>' or the person's own 'p:' id."""
    return principal if kind == "person" else "g:" + principal


def load_people(cur, directory: list[str]) -> None:
    """Groups, nesting, every directory person with one team, and the test seats."""
    check_seats()
    with cur.copy("COPY ps.groups (group_id) FROM STDIN") as cp:
        for g in all_groups():
            cp.write_row((g,))
    rows = [(parent, "group", kid, None) for parent, kids in GROUP_TREE.items() for kid in kids]
    seat_ids = {s.person for s in SEATS}
    people = [(p, p[2:].replace("-", " ").title()) for p in directory if p not in seat_ids]
    rows += [(team_of(p), "person", p, None) for p, _ in people]
    for s in SEATS:
        people.append((s.person, s.display))
        term = "now() + interval '180 days'" if s.person == "p:seat-contractor-active" else None
        for g in s.groups:
            rows.append((g, "person", s.person, term))
        for g in s.expired:
            rows.append((g, "person", s.person, "now() - interval '1 day'"))
    with cur.copy("COPY ps.people (person_id, display) FROM STDIN") as cp:
        for row in people:
            cp.write_row(row)
    for group_id, kind, member, until in rows:
        cur.execute(
            "INSERT INTO ps.memberships (group_id, member_kind, member_id, valid_until) "
            f"VALUES (%s, %s, %s, {until or 'NULL'})",
            (group_id, kind, member),
        )


def load_documents(cur, parquet: str, grants_path: Path) -> tuple[int, int]:
    """Documents, passages and grants, batch by batch. Returns (documents, passages)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet)
    ndocs = npass = 0
    uid = UniqueIds()
    with grants_path.open() as gf:
        for batch in pf.iter_batches(batch_size=BATCH, columns=["doc_id", "source_type", "title", "content"]):
            ids, src, title, content = (batch.column(i).to_pylist() for i in range(4))
            ids = [uid(d) for d in ids]
            grants = [json.loads(next(gf)) for _ in ids]
            with cur.copy("COPY ps.documents (doc_id, source, title) FROM STDIN") as cp:
                for d, s, t in zip(ids, src, title, strict=True):
                    cp.write_row((d, s, t))
            with cur.copy("COPY ps.grants (doc_id, principal_key, scope, effect) FROM STDIN") as cp:
                for d, g in zip(ids, grants, strict=True):
                    if g["doc_id"] != d:
                        raise SystemExit(f"grants.jsonl out of step at {d}")
                    seen = set()
                    for kind, principal, scope in g["grants"]:
                        key = (principal_key(kind, principal), scope)
                        if key not in seen:
                            seen.add(key)
                            cp.write_row((d, key[0], scope, "allow"))
            with cur.copy("COPY ps.passages (doc_id, ord, level, section, body, title) FROM STDIN") as cp:
                for d, s, t, c in zip(ids, src, title, content, strict=True):
                    for i, (sec, body) in enumerate(chunk(c or "")):
                        cp.write_row((d, i, passage_level(s, sec), sec, body.replace("\x00", ""), t))
                        npass += 1
            ndocs += len(ids)
            print(ndocs, npass, flush=True)
    return ndocs, npass


def main() -> None:
    """Load everything in one transaction, then build indexes and mark permissions fresh."""
    import psycopg

    parquet, derived, url = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    directory = json.loads((derived / "directory.json").read_text())
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        load_people(cur, directory)
        ndocs, npass = load_documents(cur, parquet, derived / "grants.jsonl")
        cur.execute("CREATE INDEX passages_tsv ON ps.passages USING gin (tsv)")
        cur.execute("CREATE INDEX passages_doc ON ps.passages (doc_id, ord)")
        cur.execute("CREATE INDEX grants_doc ON ps.grants (doc_id)")
        cur.execute("CREATE INDEX memberships_member ON ps.memberships (member_kind, member_id)")
        cur.execute("INSERT INTO ps.sync_state (synced_at, version) VALUES (now(), 1)")
        print("loaded", ndocs, "documents and", npass, "passages")


if __name__ == "__main__":
    main()
