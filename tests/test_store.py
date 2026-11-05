"""Postgres store, run only when MARGINALIA_TEST_DATABASE_URL is set."""

import os

import pytest

from marginalia import store
from marginalia.chunking import Chunk

URL = os.environ.get("MARGINALIA_TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="MARGINALIA_TEST_DATABASE_URL not set")


class _Manifest:
    commit = "deadbeef"
    committed_at = "2026-01-01T00:00:00+00:00"
    fetched_at = "2026-01-02T00:00:00+00:00"
    sections = ("a",)
    files = 1
    licence = "CC BY-SA 4.0"


def _chunk(cid, path, heading, text):
    return Chunk(cid, "heading", path, "T", heading, text, text, 0, len(text))


def test_fulltext_ranks_the_matching_chunk_first():
    """A query's words find the chunk that holds them; a strategy filter hides the others."""
    with store.connect(URL) as con:
        con.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS corpus_runs")
        store.ensure_schema(con)
        store.record_run(con, _Manifest())
        store.replace_chunks(
            con,
            "heading",
            "deadbeef",
            [
                _chunk("c1", "a.md", "T > Travel", "Flights must be booked fourteen days ahead of travel."),
                _chunk("c2", "a.md", "T > Meals", "Meals are reimbursed up to the daily limit."),
            ],
        )
        assert store.count(con, "heading") == 2
        hits = store.fulltext(con, "heading", "how far ahead do I book flights?", 5)
        assert hits[0][0] == "c1"
        assert store.fulltext(con, "fixed", "flights", 5) == []
        assert store.fetch_chunks(con, ["c2"])["c2"]["heading_path"] == "T > Meals"
        assert store.tsquery("the the") == "the"


def test_bm25_from_store_uses_postgres_lexemes():
    """Chunk lexemes and query lexemes share Postgres's stemmer, so 'flights' finds 'flight'."""
    from marginalia.bm25 import BM25, lexemes

    with store.connect(URL) as con:
        idx = BM25.from_store(con, "heading")
        assert len(idx.ids) == 2
        hits = idx.search(lexemes(con, "booking flights"), 5)
        assert hits and hits[0][0] == "c1"


def test_fulltext_and_id_sets_honour_path_patterns():
    """A path filter keeps a matching chunk out of the full-text arm and out of the allowed id set."""
    with store.connect(URL) as con:
        con.execute("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS corpus_runs")
        store.ensure_schema(con)
        store.record_run(con, _Manifest())
        store.replace_chunks(
            con,
            "heading",
            "deadbeef",
            [
                _chunk("c1", "content/handbook/finance/travel.md", "T", "Flights are booked ahead."),
                _chunk("c2", "content/handbook/about/values.md", "T", "Flights of fancy are valued."),
            ],
        )
        assert store.sections(con, "heading") == ["about", "finance"]
        assert [c for c, _ in store.fulltext(con, "heading", "flights", 5)] == ["c1", "c2"]
        only_about = ["content/handbook/about/%"]
        assert [c for c, _ in store.fulltext(con, "heading", "flights", 5, only_about)] == ["c2"]
        assert store.fulltext(con, "heading", "flights", 5, []) == []
        assert store.chunk_ids_under(con, "heading", only_about) == {"c2"}
        assert store.chunk_ids_under(con, "heading", []) == set()
