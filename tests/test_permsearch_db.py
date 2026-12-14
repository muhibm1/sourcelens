"""The database enforces the rule by itself: row level security, signed identity, and the traps.

Needs a local Postgres 16 reachable as postgres on 127.0.0.1:5432 (or the superuser URL in
SOURCELENS_TEST_ADMIN_URL); skipped otherwise. Builds a throwaway database `ps_test` (or the name
in SOURCELENS_TEST_PERMSEARCH_DB) from schema.sql and rules.sql with a small company, then checks
every person against every document against the independent Python check, and tries the routes
by which a search role usually ends up seeing too much.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path

import pytest

from permsearch.access import Access
from permsearch.gateway import Audit, Gateway, make_token, verify_chain
from permsearch.seats import SEATS

psycopg = pytest.importorskip("psycopg")
ROOT = Path(__file__).resolve().parents[1] / "permsearch"
ADMIN = os.environ.get("SOURCELENS_TEST_ADMIN_URL", "postgresql://postgres@127.0.0.1:5432/")
# The search login on the same server: the admin URL with its user swapped for ps_search.
SEARCH = re.sub(r"^(postgresql://)[^@/]*@", r"\1ps_search@", ADMIN)
# The superuser the search role must never become.
ADMIN_USER = re.match(r"^postgresql://([^@/:]*)", ADMIN).group(1)
DB = os.environ.get("SOURCELENS_TEST_PERMSEARCH_DB", "ps_test")
DIRECTORY = ["p:alice-ng", "p:bob-ruiz"]
DOCS = [
    ("eng", "confluence", "Runtime design notes", [["group", "engineering", "body"]]),
    ("all", "confluence", "Holiday calendar", [["group", "all-staff", "body"]]),
    (
        "all-but-sales",
        "confluence",
        "Reorg memo",
        [["group", "all-staff", "body"], ["group", "sales", "body", "deny"]],
    ),
    ("ticket", "jira", "Pool slow", [["group", "customer-facing", "body"], ["group", "support", "internal"]]),
    ("alice-mail", "gmail", "Offer details", [["person", "p:alice-ng", "body"]]),
    ("secret", "confluence", "Project ZEPHYRA acquisition", [["group", "leadership", "body"]]),
    ("nobody", "google_drive", "Orphan file", []),
]
BODIES = {"ticket": "description:\nzephyra pool slow\n\ninternal_notes:\nzephyra root cause staff only"}
PEOPLE = DIRECTORY + [s.person for s in SEATS] + ["p:not-in-company", None]


def admin(dbname: str = "postgres"):
    """An autocommit superuser connection."""
    return psycopg.connect(ADMIN + dbname, autocommit=True, connect_timeout=3)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Build ps_test with the small company and return (key, access, tmp dir)."""
    try:
        with admin() as c:
            c.execute(f"DROP DATABASE IF EXISTS {DB} WITH (FORCE)")
            c.execute(f"CREATE DATABASE {DB}")
    except psycopg.OperationalError:
        pytest.skip("no local Postgres")
    from permsearch.chunk import chunk
    from permsearch.load import load_people
    from permsearch.policy import passage_level

    tmp = tmp_path_factory.mktemp("ps")
    key = secrets.token_bytes(32)
    with admin(DB) as c:
        c.execute((ROOT / "schema.sql").read_text())
        with c.cursor() as cur:
            load_people(cur, DIRECTORY)
            for doc_id, source, title, grants in DOCS:
                cur.execute("INSERT INTO ps.documents VALUES (%s,%s,%s)", (doc_id, source, title))
                body = BODIES.get(doc_id, f"zephyra {title}")
                for i, (sec, text) in enumerate(chunk(body)):
                    cur.execute(
                        "INSERT INTO ps.passages (doc_id, ord, level, section, body) VALUES (%s,%s,%s,%s,%s)",
                        (doc_id, i, passage_level(source, sec), sec, text),
                    )
                for g in grants:
                    k = g[1] if g[0] == "person" else "g:" + g[1]
                    cur.execute(
                        "INSERT INTO ps.grants VALUES (%s,%s,%s,%s)",
                        (doc_id, k, g[2], g[3] if len(g) > 3 else "allow"),
                    )
            cur.execute("INSERT INTO ps.sync_state (synced_at, version) VALUES (now(), 1)")
        c.execute((ROOT / "acl.sql").read_text())
        c.execute((ROOT / "rules.sql").read_text())
        c.execute("INSERT INTO ps.secrets VALUES ('gateway', %s)", (key,))
    gfile = tmp / "grants.jsonl"
    gfile.write_text("".join(json.dumps({"doc_id": d, "grants": g}) + "\n" for d, _, _, g in DOCS))
    return key, Access(DIRECTORY, [gfile]), tmp


def search_conn():
    """A connection as the search login, the way the gateway connects."""
    return psycopg.connect(SEARCH + DB, connect_timeout=3)


def reader_conn():
    """A connection acting as ps_reader, the role the read rule is written for. Only the search
    functions run as this role in service; tests use it to check the rule row by row."""
    return psycopg.connect(ADMIN + DB, connect_timeout=3, options="-c role=ps_reader")


def visible(conn, token: str | None) -> set[tuple[str, str]]:
    """(doc, level) pairs the search role sees in one transaction, acting with this token."""
    with conn.transaction(), conn.cursor() as cur:
        if token is not None:
            cur.execute("SELECT ps.become(%s)", (token,))
        cur.execute("SELECT doc_id, level FROM ps.passages")
        return set(cur.fetchall())


def test_every_person_every_document_matches_the_second_check(world):
    """The database and the independent Python check agree for every person and passage."""
    key, access, _ = world
    with reader_conn() as conn:
        for person in PEOPLE:
            token = make_token(person, key) if person and person.startswith("p:") else None
            got = visible(conn, token)
            want = {
                (d, lvl)
                for d, _, _, _ in DOCS
                for lvl in ("body", "internal")
                if (d, lvl) in ALL_PASSAGES(conn) and access.may_read(person, d, lvl)
            }
            assert got == want, person


_PASSAGES: set = set()


def ALL_PASSAGES(conn):  # noqa: N802
    """Every (doc, level) pair that exists, read once as a superuser."""
    if not _PASSAGES:
        with admin(DB) as c:
            _PASSAGES.update(c.execute("SELECT doc_id, level FROM ps.passages").fetchall())
    return _PASSAGES


def test_admit_and_deny_examples(world):
    """Spot checks: nesting, deny over allow, internal notes, personal mail, leadership only."""
    key, _, _ = world
    with reader_conn() as conn:
        eng = {d for d, _ in visible(conn, make_token("p:seat-runtime-eng", key))}
        sales = {d for d, _ in visible(conn, make_token("p:seat-account-exec", key))}
        assert "eng" in eng and "eng" not in sales
        assert "all-but-sales" in eng and "all-but-sales" not in sales
        assert ("ticket", "internal") in visible(conn, make_token("p:seat-support-agent", key))
        assert ("ticket", "internal") not in visible(conn, make_token("p:seat-csm", key))
        assert "alice-mail" in {d for d, _ in visible(conn, make_token("p:alice-ng", key))}
        assert "alice-mail" not in {d for d, _ in visible(conn, make_token("p:bob-ruiz", key))}
        assert "secret" in {d for d, _ in visible(conn, make_token("p:seat-executive", key))}
        assert "secret" not in eng


def test_no_token_forged_token_expired_token_see_nothing(world):
    """Without a valid, unexpired token signed with the gateway key, nothing is visible."""
    key, _, _ = world
    with reader_conn() as conn:
        assert visible(conn, None) == set()
        assert visible(conn, make_token("p:seat-executive", secrets.token_bytes(32))) == set()
        assert visible(conn, make_token("p:seat-executive", key, ttl_seconds=-5)) == set()
        good = make_token("p:seat-runtime-eng", key)
        assert visible(conn, good.replace("runtime-eng", "executive")) == set()
        assert visible(conn, "p:seat-executive.9999999999.' OR 1=1 --") == set()


def test_setting_a_variable_does_not_grant_identity(world):
    """Claiming to be someone through a session setting does nothing."""
    with reader_conn() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT set_config('ps.person', 'p:seat-executive', true)")
        cur.execute("SELECT count(*) FROM ps.passages")
        assert cur.fetchone()[0] == 0


def test_identity_ends_with_the_transaction(world):
    """A pooled connection's next transaction starts as nobody, even with no reset."""
    key, _, _ = world
    with reader_conn() as conn:
        assert visible(conn, make_token("p:seat-executive", key))
        assert visible(conn, None) == set()


def test_a_bad_token_clears_an_earlier_identity(world):
    """A failed become inside a transaction leaves the caller nobody, not the earlier person."""
    key, _, _ = world
    with reader_conn() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT ps.become(%s)", (make_token("p:seat-executive", key),))
        cur.execute("SELECT ps.become('junk')")
        cur.execute("SELECT count(*) FROM ps.passages")
        assert cur.fetchone()[0] == 0


def test_titles_and_counts_follow_the_rule(world):
    """A hidden document's title is invisible, and so is its existence in any count."""
    key, _, _ = world
    with reader_conn() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT ps.become(%s)", (make_token("p:seat-runtime-eng", key),))
        cur.execute("SELECT title FROM ps.documents")
        titles = {r[0] for r in cur.fetchall()}
        assert "Project ZEPHYRA acquisition" not in titles and "Runtime design notes" in titles
        cur.execute("SELECT count(*) FROM ps.documents WHERE doc_id = 'secret'")
        assert cur.fetchone()[0] == 0


def test_grants_show_only_own_allows(world):
    """The search role sees only its own allow rows: no one else's access, no denies."""
    key, _, _ = world
    with reader_conn() as conn, conn.transaction(), conn.cursor() as cur:
        cur.execute("SELECT ps.become(%s)", (make_token("p:seat-account-exec", key),))
        cur.execute("SELECT DISTINCT principal_key, effect FROM ps.grants")
        rows = set(cur.fetchall())
        assert all(e == "allow" for _, e in rows)
        assert {k for k, _ in rows} <= {"g:sales", "g:go-to-market", "g:all-staff", "p:seat-account-exec"}


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM ps.passages",
        "SELECT title FROM ps.documents",
        "SELECT * FROM ps.grants",
        "EXPLAIN ANALYZE SELECT 1 FROM ps.documents WHERE doc_id = 'secret' AND title < 'P'",
        "SELECT ps.become('x')",
        "SELECT ps.me()",
        "SELECT ps.my_principals()",
        "SELECT ps.my_denied_docs()",
        "SELECT * FROM ps.memberships",
        "SELECT * FROM ps.people",
        "SELECT * FROM ps.secrets",
        "SELECT * FROM ps.sessions",
        "SELECT * FROM ps.sync_state",
        "SELECT * FROM ps.groups",
        "INSERT INTO ps.sessions VALUES (pg_backend_pid(), pg_current_xact_id(), 'p:seat-executive')",
        "INSERT INTO ps.passages (doc_id, ord, level, body) VALUES ('all', 9, 'body', 'x')",
        "UPDATE ps.sync_state SET synced_at = now()",
        "SET ROLE ps_owner",
        f"SET ROLE {ADMIN_USER}",
        "ALTER TABLE ps.passages DISABLE ROW LEVEL SECURITY",
        "SELECT ps_crypto.digest('x', 'sha256')",
    ],
)
def test_search_role_cannot_reach_around_the_rule(world, sql):
    """Every way around the rule is refused outright."""
    with search_conn() as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(sql)


def test_search_login_gets_only_what_the_rule_allows(world):
    """Through its three functions, the search login sees exactly the rule's rows, and is nobody after."""
    key, access, _ = world
    with search_conn() as conn:
        rows = conn.execute(
            "SELECT doc_id, level FROM ps.search(%s, 'zephyra', 20)", (make_token("p:seat-runtime-eng", key),)
        ).fetchall()
        assert rows and all(access.may_read("p:seat-runtime-eng", d, lvl) for d, lvl in rows)
        assert (
            conn.execute(
                "SELECT count(*) FROM ps.open_doc(%s, 'secret', 40)", (make_token("p:seat-runtime-eng", key),)
            ).fetchone()[0]
            == 0
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM ps.open_doc(%s, 'secret', 40)", (make_token("p:seat-executive", key),)
            ).fetchone()[0]
            == 1
        )
        assert conn.execute("SELECT count(*) FROM ps.search('junk', 'zephyra', 20)").fetchone()[0] == 0
        assert (
            conn.execute("SELECT ps.token_ok(%s)", (make_token("p:seat-csm", key),)).fetchone()[0]
            == "p:seat-csm"
        )
        assert (
            conn.execute("SELECT ps.token_ok(%s)", (make_token("p:seat-csm", b"x" * 32),)).fetchone()[0]
            is None
        )


def test_search_role_has_no_bypass(world):
    """The search role is not a superuser, does not own the tables, and cannot bypass the policies."""
    with admin(DB) as c:
        row = c.execute(
            "SELECT rolsuper, rolbypassrls, rolcreaterole FROM pg_roles WHERE rolname='ps_search'"
        ).fetchone()
        assert row == (False, False, False)
        owners = {
            r[0] for r in c.execute("SELECT tableowner FROM pg_tables WHERE schemaname='ps'").fetchall()
        }
        assert owners == {"ps_owner"}
        forced = c.execute(
            "SELECT bool_and(relforcerowsecurity) FROM pg_class WHERE relname IN "
            "('passages','documents','grants') AND relnamespace='ps'::regnamespace"
        ).fetchone()[0]
        assert forced


def test_stale_permissions_deny_everything(world):
    """Permission data older than its limit shows nothing to anyone, then recovers when refreshed."""
    key, _, _ = world
    with admin(DB) as c:
        c.execute("UPDATE ps.sync_state SET synced_at = now() - interval '25 hours'")
    try:
        with reader_conn() as conn:
            assert visible(conn, make_token("p:seat-executive", key)) == set()
    finally:
        with admin(DB) as c:
            c.execute("UPDATE ps.sync_state SET synced_at = now()")
    with reader_conn() as conn:
        assert visible(conn, make_token("p:seat-executive", key))


def test_revoked_membership_takes_effect_on_the_next_request(world):
    """Ending a membership removes access at once, with no cache to wait out."""
    key, _, _ = world
    tok = make_token("p:seat-runtime-eng", key)
    with reader_conn() as conn:
        assert "eng" in {d for d, _ in visible(conn, tok)}
        with admin(DB) as c:
            c.execute(
                "UPDATE ps.memberships SET valid_until = now() - interval '1 second' "
                "WHERE member_id = 'p:seat-runtime-eng'"
            )
        try:
            assert visible(conn, tok) == set()
        finally:
            with admin(DB) as c:
                c.execute(
                    "UPDATE ps.memberships SET valid_until = NULL WHERE member_id = 'p:seat-runtime-eng'"
                )


def test_gateway_second_check_and_audit(world):
    """The gateway returns only what both checks allow, and its audit chain verifies."""
    key, access, tmp = world
    audit = Audit(tmp / "audit.jsonl")
    gw = Gateway(SEARCH + DB, access, audit)
    try:
        hits = gw.search(make_token("p:seat-runtime-eng", key), "zephyra")
        assert hits and all(access.may_read("p:seat-runtime-eng", h.doc_id, h.level) for h in hits)
        assert "secret" not in {h.doc_id for h in hits}
        assert gw.search(make_token("p:seat-runtime-eng", b"wrong" * 8), "zephyra") == []
        assert [p.doc_id for p in gw.open_doc(make_token("p:seat-csm", key), "ticket")] == ["ticket"]
        # A second check that disagrees (here: told nobody may read anything) drops every row.
        gw.access = Access([], [])
        assert gw.search(make_token("p:seat-runtime-eng", key), "zephyra") == []
    finally:
        gw.close()
    n = verify_chain(tmp / "audit.jsonl")
    assert n == 4
    rows = [json.loads(x) for x in (tmp / "audit.jsonl").read_text().splitlines()]
    assert rows[-1]["dropped"] and not rows[-1]["shown"]
    assert "zephyra" not in (tmp / "audit.jsonl").read_text()


def test_audit_tampering_is_detected(world):
    """Editing any audit line breaks the chain."""
    _, _, tmp = world
    path = tmp / "tamper.jsonl"
    a = Audit(path)
    for i in range(3):
        a.write(action="search", n=i)
    lines = path.read_text().splitlines()
    lines[1] = lines[1].replace('"n": 1', '"n": 7')
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        verify_chain(path)


def test_token_expiry_is_short(world):
    """Tokens carry an expiry and the default is fifteen minutes."""
    tok = make_token("p:alice-ng", b"k" * 32, now=1000.0)
    assert tok.split(".")[1] == str(1000 + 900)
    assert time.time() > 1000


@pytest.mark.parametrize("seed", range(5))
def test_random_companies_agree_with_the_second_check(world, seed, tmp_path):
    """Random documents with random allows, denies and scopes: the database and Python agree."""
    import random

    key, _, _ = world
    rng = random.Random(seed)
    groups = [
        "all-staff",
        "engineering",
        "runtime",
        "security",
        "sales",
        "support",
        "customer-facing",
        "go-to-market",
        "leadership",
        "finance",
    ]
    people = DIRECTORY + [s.person for s in SEATS]
    docs = []
    for i in range(40):
        grants = []
        for _ in range(rng.randint(0, 3)):
            kind = rng.choice(["group", "group", "person"])
            who = rng.choice(groups) if kind == "group" else rng.choice(people)
            grants.append([kind, who, rng.choice(["body", "internal"]), rng.choice(["allow"] * 4 + ["deny"])])
        docs.append((f"rand{seed}_{i}", "jira", f"r{i}", grants))
    with admin(DB) as c:
        c.execute("DELETE FROM ps.passages WHERE doc_id LIKE 'rand%'")
        c.execute("DELETE FROM ps.grants WHERE doc_id LIKE 'rand%'")
        c.execute("DELETE FROM ps.documents WHERE doc_id LIKE 'rand%'")
        for doc_id, source, title, grants in docs:
            c.execute("INSERT INTO ps.documents VALUES (%s,%s,%s)", (doc_id, source, title))
            c.execute(
                "INSERT INTO ps.passages (doc_id, ord, level, section, body) VALUES (%s,0,'body','description','x')",  # noqa: E501
                (doc_id,),
            )
            c.execute(
                "INSERT INTO ps.passages (doc_id, ord, level, section, body) VALUES (%s,1,'internal','comments','y')",  # noqa: E501
                (doc_id,),
            )
            for g in {tuple(g) for g in grants}:
                k = g[1] if g[0] == "person" else "g:" + g[1]
                c.execute(
                    "INSERT INTO ps.grants VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                    (doc_id, k, g[2], g[3]),
                )
        c.execute("SELECT ps.refresh_acls()")
    gfile = tmp_path / "rand.jsonl"
    gfile.write_text("".join(json.dumps({"doc_id": d, "grants": g}) + "\n" for d, _, _, g in docs))
    access = Access(DIRECTORY, [gfile])
    with reader_conn() as conn:
        for person in people:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT ps.become(%s)", (make_token(person, key),))
                cur.execute("SELECT doc_id, level FROM ps.passages WHERE doc_id LIKE 'rand%%'")
                got = set(cur.fetchall())
            want = {
                (d, lvl)
                for d, _, _, _ in docs
                for lvl in ("body", "internal")
                if access.may_read(person, d, lvl)
            }
            assert got == want, (seed, person)


def test_rows_added_before_the_access_lists_are_rebuilt_are_hidden(world):
    """A passage loaded after the last rebuild has no access list yet, so nobody sees it."""
    key, _, _ = world
    with admin(DB) as c:
        c.execute("INSERT INTO ps.passages (doc_id, ord, level, body) VALUES ('all', 50, 'body', 'late row')")
    try:
        with reader_conn() as conn:
            assert ("all", "body") in visible(conn, make_token("p:seat-executive", key))
            with conn.transaction(), conn.cursor() as cur:
                cur.execute("SELECT ps.become(%s)", (make_token("p:seat-executive", key),))
                cur.execute("SELECT count(*) FROM ps.passages WHERE ord = 50")
                assert cur.fetchone()[0] == 0
    finally:
        with admin(DB) as c:
            c.execute("DELETE FROM ps.passages WHERE ord = 50")


def test_the_index_rejects_hidden_rows_before_reading_them(world):
    """Search plans put the access list in the index condition, so a hidden row that matches the
    words is never fetched and never filtered (attack round 2: the filter's cost was a timing leak)."""
    key, _, _ = world
    with admin(DB) as c:
        c.execute("SET enable_seqscan = off")
        with c.transaction(), c.cursor() as cur:
            cur.execute("SET LOCAL role ps_reader")
            cur.execute("SELECT ps.become(%s)", (make_token("p:seat-new-hire", key),))
            cur.execute(
                "EXPLAIN (ANALYZE, COSTS OFF) SELECT passage_id FROM ps.passages "
                "WHERE tsv @@ websearch_to_tsquery('english', 'zephyra')"
            )
            plan = "\n".join(r[0] for r in cur.fetchall())
    # The access list is an index condition (either index), so rows the person may not read are
    # excluded inside the index; anything a filter removes afterwards is a row they may read.
    conds = [line for line in plan.splitlines() if "Index Cond" in line]
    assert any("acls &&" in line or "acl = ANY" in line for line in conds), plan
    assert "Seq Scan" not in plan, plan


def test_search_and_open_take_the_floor_time(world):
    """A search for a word only hidden rows contain, a search for a word nobody has, and opening a
    hidden or a missing document all take at least the same floor time."""
    key, _, _ = world
    tok = make_token("p:seat-new-hire", key)
    with search_conn() as conn:
        for sql, args in [
            ("SELECT * FROM ps.search(%s, %s, 6)", (tok, "acquisition")),
            ("SELECT * FROM ps.search(%s, %s, 6)", (tok, "qqqnothere")),
            ("SELECT * FROM ps.open_doc(%s, %s, 12)", (tok, "secret")),
            ("SELECT * FROM ps.open_doc(%s, %s, 12)", (tok, "no-such-doc")),
        ]:
            t = time.perf_counter()
            assert conn.execute(sql, args).fetchall() == []
            assert time.perf_counter() - t >= 0.025
