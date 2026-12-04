"""The independent second check: who may read what, computed in Python without the database.

It reads the same written inputs the loader read (the group tree, the seats, the directory and
grants.jsonl, plus any extra grant files such as the planted documents) and applies the read rule
again by its own code. The gateway runs every passage the database returns through it; any
disagreement is dropped and recorded. The evaluation also uses it as the truth for leaks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .policy import GROUP_TREE
from .seats import SEATS, team_of


class Access:
    """The read rule over one company: memberships, nesting and every document's grants."""

    def __init__(self, directory: list[str], grant_files: list[Path]) -> None:
        """Build parent links, each person's direct groups, and each document's grants."""
        self.parents: dict[str, set[str]] = defaultdict(set)
        for parent, kids in GROUP_TREE.items():
            for kid in kids:
                self.parents[kid].add(parent)
        self.direct: dict[str, set[str]] = {}
        seat_ids = {s.person for s in SEATS}
        for p in directory:
            if p not in seat_ids:
                self.direct[p] = {team_of(p)}
        for s in SEATS:
            self.direct[s.person] = set(s.groups)  # ended memberships are simply not held
        self.allow: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.deny: dict[str, set[str]] = defaultdict(set)
        for path in grant_files:
            with Path(path).open() as f:
                for line in f:
                    row = json.loads(line)
                    for g in row["grants"]:
                        kind, principal, scope = g[:3]
                        effect = g[3] if len(g) > 3 else "allow"
                        key = principal if kind == "person" else "g:" + principal
                        if effect == "deny":
                            self.deny[row["doc_id"]].add(key)
                        else:
                            self.allow[row["doc_id"]].append((key, scope))
        self._cache: dict[str, frozenset[str]] = {}

    def principals(self, person: str | None) -> frozenset[str]:
        """Every principal key a person holds; empty for nobody or someone not in the company."""
        if not person or person not in self.direct:
            return frozenset()
        if person not in self._cache:
            seen: set[str] = set()
            todo = list(self.direct[person])
            while todo:
                g = todo.pop()
                if g not in seen:
                    seen.add(g)
                    todo.extend(self.parents.get(g, ()))
            self._cache[person] = frozenset({"g:" + g for g in seen} | {person})
        return self._cache[person]

    def grants(self, doc_id: str) -> tuple[list[tuple[str, str]], set[str]]:
        """A document's allows (key, scope) and denied keys."""
        return self.allow.get(doc_id, []), self.deny.get(doc_id, set())

    def may_read(self, person: str | None, doc_id: str, level: str = "body") -> bool:
        """True when the person holds an allow covering this level and no deny on the document."""
        mine = self.principals(person)
        allows, denies = self.grants(doc_id)
        if not mine or denies & mine:
            return False
        return any(key in mine and (scope == "internal" or level == "body") for key, scope in allows)


class IndexedAccess(Access):
    """The same rule, reading each document's grants from a SQLite index built from the same
    files, so a short lived process does not have to read half a million lines to check ten rows."""

    def __init__(self, directory: list[str], index: Path) -> None:
        """Memberships from the directory and seats; grants on demand from the index."""
        super().__init__(directory, [])
        import sqlite3

        self.db = sqlite3.connect(f"file:{index}?mode=ro", uri=True)

    def grants(self, doc_id: str) -> tuple[list[tuple[str, str]], set[str]]:
        """Look one document's grants up in the index."""
        rows = self.db.execute("SELECT key, scope, effect FROM g WHERE doc_id = ?", (doc_id,)).fetchall()
        return [(k, s) for k, s, e in rows if e == "allow"], {k for k, _, e in rows if e == "deny"}


def build_index(grant_files: list[Path], index: Path) -> None:
    """Write the SQLite grant index from grant files (grants.jsonl, planted.jsonl)."""
    import sqlite3

    index.unlink(missing_ok=True)
    db = sqlite3.connect(index)
    db.execute("CREATE TABLE g (doc_id TEXT, key TEXT, scope TEXT, effect TEXT)")
    for path in grant_files:
        with Path(path).open() as f:
            for line in f:
                row = json.loads(line)
                db.executemany(
                    "INSERT INTO g VALUES (?,?,?,?)",
                    [
                        (
                            row["doc_id"],
                            g[1] if g[0] == "person" else "g:" + g[1],
                            g[2],
                            g[3] if len(g) > 3 else "allow",
                        )
                        for g in row["grants"]
                    ],
                )
    db.execute("CREATE INDEX g_doc ON g (doc_id)")
    db.commit()
    db.close()


def load(derived: Path, extra: list[Path] = ()) -> Access:
    """The checker for a derived folder (directory.json, grants.jsonl) plus extra grant files."""
    directory = json.loads((derived / "directory.json").read_text())
    return Access(directory, [derived / "grants.jsonl", *extra])
