-- Permission aware search: roles and tables. Functions, row level security and grants are in
-- rules.sql (run it after this file and after loading). The search role owns nothing and cannot
-- bypass row level security.

DROP SCHEMA IF EXISTS ps CASCADE;
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ps_owner') THEN
    CREATE ROLE ps_owner NOLOGIN NOBYPASSRLS;
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ps_search') THEN
    CREATE ROLE ps_search LOGIN NOBYPASSRLS NOINHERIT;
  END IF;
END $$;
ALTER ROLE ps_search NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
REVOKE ALL ON SCHEMA public FROM ps_search;

CREATE SCHEMA ps AUTHORIZATION ps_owner;
SET ROLE ps_owner;

CREATE TABLE ps.people (person_id text PRIMARY KEY, display text NOT NULL);
CREATE TABLE ps.groups (group_id text PRIMARY KEY);
-- A member is a person or another group. valid_until ends a membership (a contractor's term).
CREATE TABLE ps.memberships (
  group_id    text NOT NULL REFERENCES ps.groups,
  member_kind text NOT NULL CHECK (member_kind IN ('person', 'group')),
  member_id   text NOT NULL,
  valid_until timestamptz,
  PRIMARY KEY (group_id, member_kind, member_id)
);
CREATE TABLE ps.documents (doc_id text PRIMARY KEY, source text NOT NULL, title text NOT NULL);
CREATE TABLE ps.passages (
  passage_id bigserial PRIMARY KEY,
  doc_id     text NOT NULL REFERENCES ps.documents,
  ord        int  NOT NULL,
  level      text NOT NULL CHECK (level IN ('body', 'internal')),
  section    text NOT NULL DEFAULT '',
  body       text NOT NULL,
  title      text NOT NULL DEFAULT '',  -- the document's title, so a search can match it
  tsv        tsvector GENERATED ALWAYS AS (
               setweight(to_tsvector('english', title), 'A') ||
               to_tsvector('english', section || ' ' || body)) STORED
);
-- principal_key is 'g:<group>' or 'p:<person>'. scope 'internal' also covers internal passages.
-- effect 'deny' beats any allow.
CREATE TABLE ps.grants (
  doc_id        text NOT NULL REFERENCES ps.documents,
  principal_key text NOT NULL,
  scope         text NOT NULL CHECK (scope IN ('body', 'internal')),
  effect        text NOT NULL DEFAULT 'allow' CHECK (effect IN ('allow', 'deny')),
  PRIMARY KEY (doc_id, principal_key, scope, effect)
);
-- When the permission data was last confirmed against its source. Older than the limit = deny.
CREATE TABLE ps.sync_state (
  only_row  boolean PRIMARY KEY DEFAULT true CHECK (only_row),
  synced_at timestamptz NOT NULL,
  version   bigint NOT NULL,
  max_age   interval NOT NULL DEFAULT interval '24 hours'
);

RESET ROLE;
-- Functions, policies and grants live in rules.sql, which can be re-run without reloading data.
