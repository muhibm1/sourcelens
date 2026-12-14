#!/bin/zsh
# The whole CI, on this machine: the same checks as .github/workflows/ci.yml,
# which now only runs once a week (Monday) as a second opinion on a clean machine.
#
#   ./scripts/ci-local.sh
#
# A check that cannot run here is skipped by a test of what it needs, and
# listed at the end; the weekly hosted run covers it. On success it records
# the tree it checked in build/ci-local.passed, and the pre-push hook
# (scripts/hooks/pre-push) lets that exact tree through without running
# everything again.
set -euo pipefail

repo_folder="${0:A:h:h}"
cd "$repo_folder"
mkdir -p build
rm -f build/ci-local.passed
# Read before the checks run, so a commit made meanwhile is never recorded
# as tested. Untracked files count: they are tested but not pushed.
tested_tree=""
[[ -z "$(git status --porcelain)" ]] && tested_tree="$(git rev-parse 'HEAD^{tree}')"

skipped=()
skip() { echo "SKIPPED ($1): $2"; skipped+=("$2 ($1)"); }

# pyproject.toml requires Python 3.12; the package, ruff and pytest install into .venv.
python312=""
for py in python3 python3.14 python3.13 python3.12; do
  if command -v "$py" > /dev/null && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    python312="$py"; break
  fi
done
if [[ -n "$python312" ]]; then
  [[ -d .venv ]] || "$python312" -m venv .venv
  .venv/bin/python -m pip install -q -e ".[dev]"
  echo "Lint"
  .venv/bin/ruff check .
  .venv/bin/ruff format --check .
  echo "Tests"
  # The database tests get throwaway databases on the local Postgres (127.0.0.1), with
  # unique names. cleanup drops only what this run created: on exit, on a failure,
  # and when the run is interrupted or killed.
  pg="127.0.0.1"
  created_dbs=()
  created_roles=()
  cleanup() {
    local db role
    for db in "${created_dbs[@]}"; do dropdb -h "$pg" --if-exists --force "$db" || echo "Could not drop database $db"; done
    for role in "${created_roles[@]}"; do psql -h "$pg" -d postgres -qc "DROP ROLE IF EXISTS $role" || echo "Could not drop role $role"; done
    created_dbs=()
    created_roles=()
  }
  trap cleanup EXIT
  trap 'cleanup; exit 130' INT
  trap 'cleanup; exit 143' TERM
  if command -v psql > /dev/null && command -v createdb > /dev/null && command -v dropdb > /dev/null \
      && pg_isready -q -h "$pg"; then
    run_id="$$_$(date +%s)"
    if [[ -z "${SOURCELENS_TEST_DATABASE_URL:-}" ]]; then
      created_dbs+=("sourcelens_ci_$run_id")
      createdb -h "$pg" "sourcelens_ci_$run_id"
      export SOURCELENS_TEST_DATABASE_URL="postgresql://$pg/sourcelens_ci_$run_id"
      echo "Store tests use the throwaway database sourcelens_ci_$run_id"
    fi
    # The permission search tests need a superuser, and create the cluster-wide roles
    # ps_owner, ps_search and ps_reader. Run them only when none of those exist yet,
    # so every role dropped afterwards is one this run made.
    pg_user="$(psql -h "$pg" -d postgres -Atc 'select current_user')"
    is_super="$(psql -h "$pg" -d postgres -Atc 'select rolsuper from pg_roles where rolname = current_user')"
    ps_roles="$(psql -h "$pg" -d postgres -Atc "select count(*) from pg_roles where rolname in ('ps_owner', 'ps_search', 'ps_reader')")"
    if [[ "$is_super" != t ]]; then
      skip "needs a Postgres superuser" "permission search database tests"
    elif [[ "$ps_roles" != 0 ]]; then
      skip "the roles ps_owner, ps_search or ps_reader already exist on this Postgres" "permission search database tests"
    else
      created_dbs+=("ps_ci_$run_id")
      created_roles+=(ps_search ps_reader ps_owner)
      export SOURCELENS_TEST_ADMIN_URL="postgresql://$pg_user@$pg:5432/"
      export SOURCELENS_TEST_PERMSEARCH_DB="ps_ci_$run_id"
      echo "Permission search tests use the throwaway database ps_ci_$run_id"
    fi
  else
    skip "needs a Postgres server and its psql, createdb and dropdb tools" "Postgres store tests"
    skip "needs a Postgres server and its psql, createdb and dropdb tools" "permission search database tests"
  fi
  .venv/bin/python -m pytest -q
else
  skip "needs Python 3.12" "ruff check and ruff format --check"
  skip "needs Python 3.12" "pytest"
fi

echo "Gold sets are well formed and the held-out pin matches"
python3 - <<'PY'
import hashlib, json, pathlib
for f in ("gold/dev.jsonl", "gold/dev2.jsonl", "gold/dev3.jsonl", "gold/multi.jsonl", "gold/heldout.jsonl"):
    rows = [json.loads(l) for l in pathlib.Path(f).read_text().splitlines() if l.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), f"{f}: duplicate ids"
    for r in rows:
        assert r["kind"] in {"lookup", "multi", "temporal", "trap"}, r
        assert (r["kind"] == "trap") == (not r.get("answers")), r["id"]
pin = pathlib.Path("gold/heldout.sha256").read_text().split()[0]
assert pin == hashlib.sha256(pathlib.Path("gold/heldout.jsonl").read_bytes()).hexdigest()
print("gold ok")
PY

# Only a clean tree is recorded.
[[ -n "$tested_tree" ]] && echo "$tested_tree" > build/ci-local.passed
echo "Local CI passed."
if (( ${#skipped} )); then
  echo "Skipped here, covered by the weekly hosted run:"
  printf '  %s\n' "${skipped[@]}"
fi
