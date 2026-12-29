#!/usr/bin/env bash
# Runs the tests, with throwaway databases on the local Postgres (127.0.0.1) when there is one.
# Databases and roles get dropped at the end, and only those this run created.
set -euo pipefail
cd "$(dirname "$0")/.."

pg="127.0.0.1"
store_db=""
perm_db=""
# Left out unless they get a database of their own: without one they would use ps_test, which may be yours.
pytest_args=(--ignore=tests/test_permsearch_db.py)

# Drops what this run created.
cleanup() {
  local role
  [[ -z "$store_db" ]] || dropdb -h "$pg" --if-exists --force "$store_db" || echo "Could not drop database $store_db"
  [[ -n "$perm_db" ]] || return 0
  dropdb -h "$pg" --if-exists --force "$perm_db" || echo "Could not drop database $perm_db"
  for role in ps_search ps_reader ps_owner; do
    psql -h "$pg" -d postgres -qc "DROP ROLE IF EXISTS $role" || echo "Could not drop role $role"
  done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if command -v psql > /dev/null && command -v createdb > /dev/null && command -v dropdb > /dev/null \
    && psql -w -h "$pg" -d postgres -c "select 1" > /dev/null; then
  run_id="$$_$(date +%s)"
  if [[ -z "${SOURCELENS_TEST_DATABASE_URL:-}" ]]; then
    createdb -h "$pg" "sourcelens_ci_$run_id"
    store_db="sourcelens_ci_$run_id"
    export SOURCELENS_TEST_DATABASE_URL="postgresql://$pg/$store_db"
  fi
  # The permission search tests need a superuser and create roles for the whole server. They run
  # only when none of those roles exist yet, so every role dropped afterwards is one this run made.
  read -r pg_user is_super ps_roles < <(psql -h "$pg" -d postgres -AtF ' ' -c "select current_user,
    (select rolsuper from pg_roles where rolname = current_user),
    (select count(*) from pg_roles where rolname in ('ps_owner', 'ps_search', 'ps_reader'))")
  if [[ "$is_super" != t ]]; then
    echo "SKIPPED: the permission search tests need a Postgres superuser"
  elif [[ "$ps_roles" != 0 ]]; then
    echo "SKIPPED: the permission search tests, because their roles already exist on this Postgres"
  else
    perm_db="ps_ci_$run_id"
    export SOURCELENS_TEST_ADMIN_URL="postgresql://$pg_user@$pg:5432/" SOURCELENS_TEST_PERMSEARCH_DB="$perm_db"
    pytest_args=(--)
  fi
elif [[ -n "${CI:-}" ]]; then
  echo "No Postgres to test with. On GitHub that is a mistake in the workflow."
  exit 1
else
  echo "SKIPPED: the database tests need a Postgres on this machine that lets you in without asking for a password, and its psql, createdb and dropdb"
fi
.venv/bin/python -m pytest -q "${pytest_args[@]}"
