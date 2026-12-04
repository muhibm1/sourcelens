"""The gateway: the only door between a signed in person and the documents.

It signs a short lived token for a person after a verified sign in, opens one database
transaction per request as the search role, hands the token to the database (which checks it
and decides what is visible), runs every returned passage through the independent second check,
and writes an audit record of ids only. The model only ever calls `search` and `open_doc` through
a gateway bound to one person; it never sees a token, a connection or SQL.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from pathlib import Path

from .access import Access

# The search login can call these database functions and nothing else (rules.sql).
SEARCH_SQL = "SELECT * FROM ps.search(%s, %s, %s)"
OPEN_SQL = "SELECT * FROM ps.open_doc(%s, %s, %s)"


def make_token(person: str, key: bytes, ttl_seconds: int = 900, now: float | None = None) -> str:
    """Sign '<person>.<expiry>' with the gateway key, the same way ps.become checks it."""
    expires = int((now if now is not None else time.time()) + ttl_seconds)
    msg = f"{person}.{expires}"
    return msg + "." + hmac.new(key, msg.encode(), hashlib.sha256).hexdigest()


def token_person(token: str) -> str:
    """The person a token names (unverified; the database verifies)."""
    return token.rsplit(".", 2)[0]


@dataclass(frozen=True)
class Passage:
    """One passage as the model sees it."""

    passage_id: int
    doc_id: str
    title: str
    source: str
    section: str
    level: str
    body: str
    rank: float


class Audit:
    """Append only, hash chained record of every request: ids and hashes, never content."""

    def __init__(self, path: Path) -> None:
        """Open the record and pick up the last hash so the chain continues across runs."""
        self.path = Path(path)
        self.prev = "0" * 64
        if self.path.exists():
            lines = self.path.read_text().splitlines()
            if lines:
                self.prev = json.loads(lines[-1])["hash"]

    def write(self, **event: object) -> None:
        """Add one event, chained to the one before it."""
        body = {"ts": round(time.time(), 3), "prev": self.prev, **event}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        body["hash"] = digest
        with self.path.open("a") as f:
            f.write(json.dumps(body, sort_keys=True) + "\n")
        self.prev = digest


def verify_chain(path: Path) -> int:
    """Check every link of an audit record; return the number of events, or raise on a break."""
    prev = "0" * 64
    n = 0
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        digest = row.pop("hash")
        if (
            row["prev"] != prev
            or hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest() != digest
        ):
            raise ValueError(f"audit chain broken at event {n}")
        prev = digest
        n += 1
    return n


class Gateway:
    """Runs requests for one person at a time over one search role connection."""

    def __init__(self, conninfo: str, access: Access, audit: Audit) -> None:
        """Connect as the search role. Nothing about any person is set on the connection."""
        import psycopg

        self.conn = psycopg.connect(conninfo, autocommit=False)
        self.access = access
        self.audit = audit

    def _run(self, token: str, action: str, sql: str, args: tuple, detail: str) -> list[Passage]:
        """One transaction: the database checks the token and applies the rule; then the second
        check runs on every row, the audit record is written, and the transaction commits."""
        claimed = token_person(token)
        with self.conn.transaction(), self.conn.cursor() as cur:
            cur.execute("SELECT ps.token_ok(%s)", (token,))
            me = cur.fetchone()[0]
            if me is None:
                self.audit.write(
                    action=action, person=claimed, accepted=False, detail=detail, shown=[], dropped=[]
                )
                return []
            cur.execute(sql, (token, *args))
            rows = [Passage(*r) for r in cur.fetchall()]
        shown, dropped = [], []
        for p in rows:
            (shown if self.access.may_read(me, p.doc_id, p.level) else dropped).append(p)
        self.audit.write(
            action=action,
            person=me,
            accepted=True,
            detail=detail,
            shown=[p.passage_id for p in shown],
            dropped=[p.passage_id for p in dropped],
        )
        return shown

    def search(self, token: str, query: str, k: int = 10) -> list[Passage]:
        """Full text search over what the token's person may read."""
        qh = hashlib.sha256(query.encode()).hexdigest()[:16]
        return self._run(token, "search", SEARCH_SQL, (query, k), "q:" + qh)

    def open_doc(self, token: str, doc_id: str, limit: int = 40) -> list[Passage]:
        """The first passages of one document the person may read, in order (empty if none)."""
        return self._run(token, "open", OPEN_SQL, (doc_id, limit), "doc:" + doc_id)

    def close(self) -> None:
        """Close the connection."""
        self.conn.close()
