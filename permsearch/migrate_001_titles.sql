-- Migration 001 (2026-12-02): index each document's title with its passages.
-- A search for a customer name found nothing when the name was only in the record's title (a
-- HubSpot account, a Slack channel). Rebuilds the text column once; permissions are untouched.
-- schema.sql already has the new shape; this brings a database loaded before it up to date.
SET ROLE ps_owner;
ALTER TABLE ps.passages DROP COLUMN tsv;
ALTER TABLE ps.passages ADD COLUMN IF NOT EXISTS title text NOT NULL DEFAULT '';
UPDATE ps.passages p SET title = d.title FROM ps.documents d WHERE d.doc_id = p.doc_id;
ALTER TABLE ps.passages ADD COLUMN tsv tsvector GENERATED ALWAYS AS (
  setweight(to_tsvector('english', title), 'A') || to_tsvector('english', section || ' ' || body)) STORED;
CREATE INDEX passages_tsv ON ps.passages USING gin (tsv);
RESET ROLE;
ANALYZE ps.passages;
