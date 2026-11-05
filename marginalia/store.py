"""Postgres: the chunks, their provenance and the full-text arm of retrieval.

One table per strategy would hide the comparison, so every chunk row carries its `strategy`
and every query filters on it. The `tsv` column is generated from title, heading path and text,
indexed with GIN. Ranking is Postgres's `ts_rank_cd`, which is not BM25 and is named as such in
every report. Connection string: `MARGINALIA_DATABASE_URL` (default a local trust-auth server).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from contextlib import contextmanager
from typing import Any

import psycopg

from .chunking import Chunk

DEFAULT_URL = "postgresql://postgres@127.0.0.1:5432/marginalia"

SCHEMA = """
CREATE TABLE IF NOT EXISTS corpus_runs (
    commit_sha TEXT PRIMARY KEY,
    committed_at TIMESTAMPTZ NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL,
    sections TEXT[] NOT NULL,
    files INTEGER NOT NULL,
    licence TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    strategy TEXT NOT NULL,
    commit_sha TEXT NOT NULL REFERENCES corpus_runs(commit_sha),
    path TEXT NOT NULL,
    title TEXT NOT NULL,
    heading_path TEXT NOT NULL,
    text TEXT NOT NULL,
    embed_text TEXT NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    tsv TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(heading_path, '')), 'B') ||
        to_tsvector('english', text)
    ) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_strategy ON chunks (strategy);
"""

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'-]*")


def database_url() -> str:
    """The connection string in use."""
    return os.environ.get("MARGINALIA_DATABASE_URL", DEFAULT_URL)


@contextmanager
def connect(url: str | None = None):
    """A connection that commits on success and rolls back on error."""
    with psycopg.connect(url or database_url()) as con:
        yield con


def ensure_schema(con: psycopg.Connection) -> None:
    """Create the tables and indexes if they are missing; never alters an existing one."""
    con.execute(SCHEMA)
    con.commit()


def record_run(con: psycopg.Connection, manifest: Any) -> None:
    """Store the corpus manifest a set of chunks belongs to."""
    con.execute(
        """INSERT INTO corpus_runs (commit_sha, committed_at, fetched_at, sections, files, licence)
           VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (commit_sha) DO NOTHING""",
        (
            manifest.commit,
            manifest.committed_at,
            manifest.fetched_at,
            list(manifest.sections),
            manifest.files,
            manifest.licence,
        ),
    )
    con.commit()


def replace_chunks(con: psycopg.Connection, strategy: str, commit_sha: str, chunks: Iterable[Chunk]) -> int:
    """Delete the strategy's rows and insert the given chunks; returns how many were inserted."""
    rows = [
        (
            c.chunk_id,
            c.strategy,
            commit_sha,
            c.path,
            c.title,
            c.heading_path,
            c.text,
            c.embed_text,
            c.start_char,
            c.end_char,
        )
        for c in chunks
    ]
    with con.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE strategy = %s", (strategy,))
        with cur.copy(
            "COPY chunks (chunk_id, strategy, commit_sha, path, title, heading_path, text, embed_text, "
            "start_char, end_char) FROM STDIN"
        ) as copy:
            for row in rows:
                copy.write_row(row)
    con.commit()
    return len(rows)


def tsquery(question: str) -> str:
    """OR the question's words so a long question still matches a short passage."""
    words = {w.lower() for w in _WORD.findall(question)}
    words = {w for w in words if len(w) > 1}
    return " | ".join(sorted(words))


def fulltext(
    con: psycopg.Connection,
    strategy: str,
    question: str,
    k: int,
    path_patterns: Sequence[str] | None = None,
) -> list[tuple[str, float]]:
    """Top `k` chunk ids by `ts_rank_cd`, best first; an empty query returns nothing.

    With `path_patterns`, only chunks whose path matches one of the LIKE patterns are ranked at
    all; an empty list means no page is readable and nothing is returned.
    """
    q = tsquery(question)
    if not q or path_patterns is not None and not path_patterns:
        return []
    where = "strategy = %s AND tsv @@ query"
    params: list[Any] = [q, strategy]
    if path_patterns is not None:
        where += " AND path LIKE ANY(%s)"
        params.append(list(path_patterns))
    params.append(k)
    rows = con.execute(
        f"""SELECT chunk_id, ts_rank_cd(tsv, query, 32) AS rank
            FROM chunks, to_tsquery('english', %s) query
            WHERE {where}
            ORDER BY rank DESC, chunk_id LIMIT %s""",
        params,
    ).fetchall()
    return [(r[0], float(r[1])) for r in rows]


def chunk_ids_under(con: psycopg.Connection, strategy: str, path_patterns: Sequence[str]) -> set[str]:
    """The chunk ids of a strategy whose path matches one of the LIKE patterns."""
    if not path_patterns:
        return set()
    rows = con.execute(
        "SELECT chunk_id FROM chunks WHERE strategy = %s AND path LIKE ANY(%s)",
        (strategy, list(path_patterns)),
    ).fetchall()
    return {r[0] for r in rows}


def fetch_chunks(con: psycopg.Connection, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The stored rows for `ids`, keyed by chunk id."""
    if not ids:
        return {}
    rows = con.execute(
        """SELECT chunk_id, strategy, path, title, heading_path, text, embed_text, start_char, end_char
           FROM chunks WHERE chunk_id = ANY(%s)""",
        (list(ids),),
    ).fetchall()
    keys = (
        "chunk_id",
        "strategy",
        "path",
        "title",
        "heading_path",
        "text",
        "embed_text",
        "start_char",
        "end_char",
    )
    return {r[0]: dict(zip(keys, r, strict=True)) for r in rows}


def all_chunks(con: psycopg.Connection, strategy: str) -> list[tuple[str, str]]:
    """(chunk_id, embed_text) for every chunk of a strategy, in id order."""
    rows = con.execute(
        "SELECT chunk_id, embed_text FROM chunks WHERE strategy = %s ORDER BY chunk_id", (strategy,)
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


def sections(con: psycopg.Connection, strategy: str) -> list[str]:
    """The handbook sections (path segment after content/handbook/) a strategy has chunks in."""
    rows = con.execute(
        """SELECT DISTINCT split_part(path, '/', 3) FROM chunks
           WHERE strategy = %s AND path LIKE 'content/handbook/%%'""",
        (strategy,),
    ).fetchall()
    return sorted(r[0] for r in rows)


def count(con: psycopg.Connection, strategy: str) -> int:
    """How many chunks a strategy has."""
    return int(con.execute("SELECT count(*) FROM chunks WHERE strategy = %s", (strategy,)).fetchone()[0])
