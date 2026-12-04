-- Access lists: one row per distinct set of readers. Run as a superuser after loading and after
-- every permission sync (it is the sync step's last action), then run rules.sql.
--
-- Why this exists. Round two of the attack tests showed that when the database finds rows first
-- and checks the read rule second, the time a search takes depends on how many hidden rows
-- matched, so a caller with no access could test whether a word appears in documents they cannot
-- open. Each passage now carries the id of its access list, and the search index holds the words
-- and the access list side by side. The index answers "matches the words AND is on a list the
-- caller is on" before any row is read, so hidden rows are never fetched and never filtered.

SET ROLE ps_owner;

CREATE TABLE IF NOT EXISTS ps.acls (
  acl_id     serial PRIMARY KEY,
  allow_keys text[] NOT NULL,
  deny_keys  text[] NOT NULL,
  UNIQUE (allow_keys, deny_keys)
);
ALTER TABLE ps.passages ADD COLUMN IF NOT EXISTS acl int;
ALTER TABLE ps.passages ADD COLUMN IF NOT EXISTS acls int[];
ALTER TABLE ps.documents ADD COLUMN IF NOT EXISTS acl int;

-- The readers of one document at one level: allows that reach the level, and every deny.
CREATE OR REPLACE FUNCTION ps.acl_keys(doc text, lvl text, OUT allow_keys text[], OUT deny_keys text[])
LANGUAGE sql STABLE AS $$
  SELECT coalesce(array_agg(DISTINCT principal_key ORDER BY principal_key)
                    FILTER (WHERE effect = 'allow' AND (scope = 'internal' OR lvl = 'body')), '{}'),
         coalesce(array_agg(DISTINCT principal_key ORDER BY principal_key)
                    FILTER (WHERE effect = 'deny'), '{}')
    FROM ps.grants WHERE doc_id = doc
$$;

-- Recompute every access list from the grants table.
CREATE OR REPLACE FUNCTION ps.refresh_acls() RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
  CREATE TEMP TABLE doc_acl ON COMMIT DROP AS
    SELECT d.doc_id, l.lvl, k.allow_keys, k.deny_keys
      FROM ps.documents d CROSS JOIN (VALUES ('body'), ('internal')) l(lvl),
           LATERAL ps.acl_keys(d.doc_id, l.lvl) k;
  INSERT INTO ps.acls (allow_keys, deny_keys)
    SELECT DISTINCT allow_keys, deny_keys FROM doc_acl
  ON CONFLICT DO NOTHING;
  CREATE INDEX ON doc_acl (doc_id, lvl);
  ANALYZE doc_acl;
  UPDATE ps.passages p SET acl = a.acl_id, acls = ARRAY[a.acl_id]
    FROM doc_acl x JOIN ps.acls a USING (allow_keys, deny_keys)
   WHERE x.doc_id = p.doc_id AND x.lvl = p.level
     AND p.acl IS DISTINCT FROM a.acl_id;
  UPDATE ps.documents d SET acl = a.acl_id
    FROM doc_acl x JOIN ps.acls a USING (allow_keys, deny_keys)
   WHERE x.doc_id = d.doc_id AND x.lvl = 'body'
     AND d.acl IS DISTINCT FROM a.acl_id;
END $$;

SELECT ps.refresh_acls();

-- Search index: words and access list together. The old words-only index is dropped so that no
-- plan can find hidden rows by their words alone.
DROP INDEX IF EXISTS ps.passages_tsv;
CREATE INDEX IF NOT EXISTS passages_tsv_acl ON ps.passages USING gin (tsv, acls);
-- Open a document: the document id and the access list together, for the same reason.
DROP INDEX IF EXISTS ps.passages_doc;
CREATE INDEX IF NOT EXISTS passages_doc_acl ON ps.passages (doc_id, acl, ord);
CREATE INDEX IF NOT EXISTS documents_doc_acl ON ps.documents (doc_id, acl);
-- Finding the lists a person is on: one lookup per request, so it must not scan every list.
CREATE INDEX IF NOT EXISTS acls_allow ON ps.acls USING gin (allow_keys);
ANALYZE ps.passages;
ANALYZE ps.documents;
ANALYZE ps.acls;

RESET ROLE;
