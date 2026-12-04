-- Permission aware search: who the caller is, the read rule, and what the search role may touch.
-- Re-runnable. Run as a superuser after schema.sql (and after loading, if loading is slow with
-- the policies on).
--
-- Three roles. ps_owner owns the tables. ps_reader (no login) is the only role the read rule is
-- written for; it reads through row level security and is reachable only through the two search
-- functions, which it owns. ps_search (the login the search service uses) can do exactly three
-- things: ps.search, ps.open_doc and ps.token_ok. It cannot select from any table, so it cannot
-- add its own conditions to a query, and so cannot use the query planner as a side channel
-- (attack round 1: leakproof comparisons plus EXPLAIN ANALYZE read hidden titles one character
-- at a time when the search role could query tables directly).
--
-- Identity. Each function takes a token the gateway signed for a verified sign in. The database
-- checks the signature and the expiry, acts as that person for that one call, then forgets them.
-- The model never sees a token and never writes SQL.
--
-- The rule. A passage is readable when the permission data is fresh, one of the person's
-- principals (themselves, their groups, and every group containing those, with ended memberships
-- left out) holds an allow at a scope that covers the passage, and none of them holds a deny.

CREATE SCHEMA IF NOT EXISTS ps_crypto;
CREATE EXTENSION IF NOT EXISTS pgcrypto SCHEMA ps_crypto;
REVOKE ALL ON SCHEMA ps_crypto FROM PUBLIC;
GRANT USAGE ON SCHEMA ps_crypto TO ps_owner;
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ps_reader') THEN
    CREATE ROLE ps_reader NOLOGIN NOBYPASSRLS;
  END IF;
END $$;

-- Full text match (tsvector @@ tsquery) is not marked leakproof in stock Postgres, so under row
-- level security the planner refuses to use the text index before the policy runs and scans all
-- 2.5M passages per search (10 s). The match can only raise an error about the query itself,
-- never about a row's contents, so it cannot leak a hidden row; marking it leakproof lets the
-- index run first while the policy still filters every row. Tested in test_permsearch_db.py.
ALTER FUNCTION pg_catalog.ts_match_vq(tsvector, tsquery) LEAKPROOF;

SET ROLE ps_owner;

DROP POLICY IF EXISTS passages_read ON ps.passages;
DROP POLICY IF EXISTS passages_owner ON ps.passages;
DROP POLICY IF EXISTS documents_read ON ps.documents;
DROP POLICY IF EXISTS documents_owner ON ps.documents;
DROP POLICY IF EXISTS grants_mine ON ps.grants;
DROP POLICY IF EXISTS grants_owner ON ps.grants;
DROP FUNCTION IF EXISTS ps.can_read(text, text, text[]);
DROP FUNCTION IF EXISTS ps.principals_of(text);
DROP FUNCTION IF EXISTS ps.current_person();
DROP FUNCTION IF EXISTS ps.become(text);
DROP FUNCTION IF EXISTS ps.me();
DROP FUNCTION IF EXISTS ps.my_principals();
DROP FUNCTION IF EXISTS ps.my_denied_docs();
DROP FUNCTION IF EXISTS ps.my_acls();
DROP FUNCTION IF EXISTS ps.pad(timestamptz);
DROP FUNCTION IF EXISTS ps.fresh();
DROP FUNCTION IF EXISTS ps.forget();
DROP FUNCTION IF EXISTS ps.search(text, text, int);
DROP FUNCTION IF EXISTS ps.open_doc(text, text, int);
DROP FUNCTION IF EXISTS ps.token_ok(text);

-- The gateway's signing key. Written by the setup step from the environment, never from a file
-- in the repository. The search role has no grant on this table.
CREATE TABLE IF NOT EXISTS ps.secrets (name text PRIMARY KEY, value bytea NOT NULL);
-- Who each open transaction is acting for. Unlogged: identity does not survive a crash.
CREATE UNLOGGED TABLE IF NOT EXISTS ps.sessions (
  backend_pid int  NOT NULL,
  xact        xid8 NOT NULL,
  person      text NOT NULL,
  PRIMARY KEY (backend_pid, xact)
);

-- Check a gateway token '<person>.<expires unix seconds>.<hex HMAC-SHA256>' and, if it is good,
-- act as that person for the rest of this transaction only. Any failure leaves the caller nobody.
CREATE FUNCTION ps.become(token text) RETURNS boolean
LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = pg_catalog, ps, ps_crypto AS $$
DECLARE
  parts text[];
  k bytea;
BEGIN
  DELETE FROM ps.sessions WHERE backend_pid = pg_backend_pid();
  parts := regexp_match(token, '^(p:[a-z][a-z-]{0,80})\.([0-9]{1,12})\.([0-9a-f]{64})$');
  IF parts IS NULL OR parts[2]::bigint < extract(epoch FROM clock_timestamp()) THEN
    RETURN false;
  END IF;
  SELECT value INTO k FROM ps.secrets WHERE name = 'gateway';
  IF k IS NULL OR encode(hmac(convert_to(parts[1] || '.' || parts[2], 'UTF8'), k, 'sha256'), 'hex')
                  IS DISTINCT FROM parts[3] THEN
    RETURN false;
  END IF;
  INSERT INTO ps.sessions VALUES (pg_backend_pid(), pg_current_xact_id(), parts[1]);
  RETURN true;
END $$;

-- The person this transaction acts for, or NULL. Only a known person counts.
CREATE FUNCTION ps.me() RETURNS text
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
  SELECT s.person FROM ps.sessions s JOIN ps.people p ON p.person_id = s.person
   WHERE s.backend_pid = pg_backend_pid() AND s.xact = pg_current_xact_id_if_assigned()
$$;

-- Every principal key the current person holds, or an empty array for nobody.
CREATE FUNCTION ps.my_principals() RETURNS text[]
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
  WITH RECURSIVE me(person) AS (SELECT ps.me()),
  g(group_id) AS (
    SELECT m.group_id FROM ps.memberships m JOIN me ON m.member_kind = 'person' AND m.member_id = me.person
     WHERE m.valid_until IS NULL OR m.valid_until > now()
    UNION
    SELECT m.group_id FROM ps.memberships m JOIN g ON m.member_kind = 'group' AND m.member_id = g.group_id
     WHERE m.valid_until IS NULL OR m.valid_until > now()
  )
  SELECT CASE WHEN (SELECT person FROM me) IS NULL THEN ARRAY[]::text[]
              ELSE array_append(ARRAY(SELECT 'g:' || group_id FROM g ORDER BY 1), (SELECT person FROM me)) END
$$;

-- Documents carrying a deny for any of the current person's principals.
CREATE FUNCTION ps.my_denied_docs() RETURNS text[]
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
  SELECT coalesce(array_agg(DISTINCT doc_id), ARRAY[]::text[]) FROM ps.grants
   WHERE effect = 'deny' AND principal_key = ANY (ps.my_principals())
$$;

-- Every access list the current person is on: one of its allows is theirs and none of its denies.
-- Access lists are built by acl.sql from the grants table.
CREATE FUNCTION ps.my_acls() RETURNS int[]
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
  WITH me AS (SELECT ps.my_principals() AS keys)
  SELECT coalesce(array_agg(a.acl_id ORDER BY a.acl_id), ARRAY[]::int[])
    FROM ps.acls a, me
   WHERE a.allow_keys && me.keys AND NOT a.deny_keys && me.keys
$$;

-- True while the permission data was confirmed against its source within its age limit.
CREATE FUNCTION ps.fresh() RETURNS boolean
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
  SELECT EXISTS (SELECT 1 FROM ps.sync_state WHERE now() - synced_at <= max_age)
$$;

-- End the current identity on this connection.
CREATE FUNCTION ps.forget() RETURNS void
LANGUAGE sql VOLATILE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
  DELETE FROM ps.sessions WHERE backend_pid = pg_backend_pid()
$$;

-- The reader sees only its own allow rows in grants, so the read rule below can be a plain
-- join (fast) without the role learning anything about anyone else's access.
ALTER TABLE ps.grants ENABLE ROW LEVEL SECURITY;
ALTER TABLE ps.grants FORCE ROW LEVEL SECURITY;
CREATE POLICY grants_mine ON ps.grants FOR SELECT TO ps_reader
  USING (effect = 'allow' AND principal_key = ANY ((SELECT ps.my_principals())::text[]));
CREATE POLICY grants_owner ON ps.grants TO ps_owner USING (true) WITH CHECK (true);

ALTER TABLE ps.passages ENABLE ROW LEVEL SECURITY;
ALTER TABLE ps.passages FORCE ROW LEVEL SECURITY;
CREATE POLICY passages_read ON ps.passages FOR SELECT TO ps_reader USING (
  (SELECT ps.fresh())
  AND acl = ANY ((SELECT ps.my_acls())::int[])
  AND acls && (SELECT ps.my_acls())::int[]);
CREATE POLICY passages_owner ON ps.passages TO ps_owner USING (true) WITH CHECK (true);

-- Titles are content too: a title can confirm a document exists. Same rule at body scope.
ALTER TABLE ps.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE ps.documents FORCE ROW LEVEL SECURITY;
CREATE POLICY documents_read ON ps.documents FOR SELECT TO ps_reader USING (
  (SELECT ps.fresh())
  AND acl = ANY ((SELECT ps.my_acls())::int[]));
CREATE POLICY documents_owner ON ps.documents TO ps_owner USING (true) WITH CHECK (true);

-- Every search and every open takes at least the same floor time, so what little work the
-- index still does for words or ids that exist only in hidden rows (reading their index entries)
-- is not visible in the response time (attack round 2 found an 8x difference before the access
-- lists moved into the index; the floor covers the small remainder).
CREATE FUNCTION ps.pad(t0 timestamptz) RETURNS void
LANGUAGE sql VOLATILE SET search_path = pg_catalog AS $$
  SELECT pg_sleep(greatest(0, 0.025 - extract(epoch FROM clock_timestamp() - t0)::float8))
$$;

-- Search: verify the token, run full text search under the read rule, forget the person.
CREATE FUNCTION ps.search(token text, q text, k int)
RETURNS TABLE (passage_id bigint, doc_id text, title text, source text, section text, level text,
               body text, rank real)
LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = pg_catalog, ps SET work_mem = '64MB' AS $$
#variable_conflict use_column
DECLARE t0 timestamptz := clock_timestamp();
BEGIN
  IF ps.become(token) THEN
    RETURN QUERY
    SELECT p.passage_id, p.doc_id, d.title, d.source, p.section, p.level, p.body, ts_rank_cd(p.tsv, w)
      FROM ps.passages p JOIN ps.documents d ON d.doc_id = p.doc_id,
           websearch_to_tsquery('english', q) w
     WHERE p.tsv @@ w
     ORDER BY 8 DESC, 1
     LIMIT least(greatest(k, 1), 20);
  END IF;
  PERFORM ps.forget();
  PERFORM ps.pad(t0);
END $$;

-- Open one document: its first passages in order, under the same rule.
CREATE FUNCTION ps.open_doc(token text, doc text, k int)
RETURNS TABLE (passage_id bigint, doc_id text, title text, source text, section text, level text,
               body text, rank real)
LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = pg_catalog, ps SET work_mem = '64MB' AS $$
#variable_conflict use_column
DECLARE t0 timestamptz := clock_timestamp();
BEGIN
  IF ps.become(token) THEN
    RETURN QUERY
    SELECT p.passage_id, p.doc_id, d.title, d.source, p.section, p.level, p.body, 0::real
      FROM ps.passages p JOIN ps.documents d ON d.doc_id = p.doc_id
     WHERE p.doc_id = doc
     ORDER BY p.ord
     LIMIT least(greatest(k, 1), 40);
  END IF;
  PERFORM ps.forget();
  PERFORM ps.pad(t0);
END $$;

-- Who a token stands for, if the database accepts it (for the audit record).
CREATE FUNCTION ps.token_ok(token text) RETURNS text
LANGUAGE plpgsql VOLATILE SECURITY DEFINER SET search_path = pg_catalog, ps AS $$
DECLARE who text;
BEGIN
  IF ps.become(token) THEN
    who := ps.me();
  END IF;
  PERFORM ps.forget();
  RETURN who;
END $$;

RESET ROLE;
ALTER FUNCTION ps.search(text, text, int) OWNER TO ps_reader;
ALTER FUNCTION ps.open_doc(text, text, int) OWNER TO ps_reader;
ALTER FUNCTION ps.token_ok(text) OWNER TO ps_reader;

-- Privileges. The reader may select the three ruled tables and call the identity functions. The
-- search login may call the three entry points and nothing else.
REVOKE ALL ON ALL TABLES IN SCHEMA ps FROM ps_search, ps_reader;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA ps FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA ps FROM ps_search, ps_reader;
GRANT USAGE ON SCHEMA ps TO ps_search, ps_reader;
GRANT SELECT ON ps.passages, ps.documents, ps.grants TO ps_reader;
GRANT EXECUTE ON FUNCTION ps.become(text), ps.me(), ps.my_principals(), ps.my_denied_docs(), ps.my_acls(), ps.fresh(),
  ps.forget(), ps.pad(timestamptz) TO ps_reader;
GRANT EXECUTE ON FUNCTION ps.search(text, text, int), ps.open_doc(text, text, int), ps.token_ok(text)
  TO ps_search;
