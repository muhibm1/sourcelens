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
if python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
  [[ -d .venv ]] || python3 -m venv .venv
  .venv/bin/python -m pip install -q -e ".[dev]"
  echo "Lint"
  .venv/bin/ruff check .
  .venv/bin/ruff format --check .
  echo "Tests"
  [[ -n "${SOURCELENS_TEST_DATABASE_URL:-}" ]] || skip "needs Postgres in SOURCELENS_TEST_DATABASE_URL" "Postgres store tests"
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
