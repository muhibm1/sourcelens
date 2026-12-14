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
  # The store tests get a throwaway database on the local Postgres, dropped at exit.
  if [[ -z "${SOURCELENS_TEST_DATABASE_URL:-}" ]]; then
    pg_host="${PGHOST:-localhost}"
    if command -v createdb > /dev/null && command -v dropdb > /dev/null && pg_isready -q -h "$pg_host"; then
      test_db="sourcelens_ci_$$_$(date +%s)"
      createdb -h "$pg_host" "$test_db"
      trap 'dropdb -h "$pg_host" --if-exists "$test_db"' EXIT
      export SOURCELENS_TEST_DATABASE_URL="postgresql://$pg_host/$test_db"
      echo "Store tests use the throwaway database $test_db"
    else
      skip "needs a Postgres server and its createdb tool" "Postgres store tests"
    fi
  fi
  # tests/test_permsearch_db.py:24 hard-codes this superuser connection and skips itself
  # without it; say so here too.
  .venv/bin/python -c 'import psycopg; psycopg.connect("postgresql://postgres@127.0.0.1:5432/postgres", connect_timeout=3).close()' 2> /dev/null \
    || skip "needs Postgres with a postgres superuser on 127.0.0.1" "permission search database tests"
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
