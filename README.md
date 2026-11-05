# Marginalia

Retrieval-augmented question answering over a real company's public handbook, with the
retrieval measured before anything is trusted.

## What this is

Ask a question of a few thousand pages of company policy and get the passages that answer it,
with the file and heading each one came from. That is the retrieval half of RAG (retrieval-
augmented generation), the pattern behind every "chat with your documents" product. The half
that usually goes unmeasured is whether the right passage was found at all. This project makes
that measurement the headline.

The corpus is the [GitLab Handbook](https://gitlab.com/gitlab-com/content-sites/handbook), the
public internal handbook of a real company, published under CC BY-SA 4.0: policies, procedures
and process pages that change every week. The first increment indexes its people, finance and
company-policy sections (624 pages, 8.9 MB of Markdown) at a pinned commit, and asks a
hand-written set of questions whose answers are known.

Everything runs locally. Embeddings and reranking use small open models on the CPU; nothing is
sent to any service, and the whole evaluation reruns from a clean checkout in minutes.

## Results

RESULTS_PLACEHOLDER

## How it works

1. **Fetch.** `marginalia fetch --commit <sha>` checks out the named handbook sections at one
   commit and writes `corpus/manifest.json` (commit, date, sections, file count, licence).
2. **Chunk.** Every page is cut three ways, so the choice can be measured: `fixed` (250-word
   windows, 50 overlap), `heading` (one chunk per heading section, long ones split at
   paragraphs) and `heading+` (same cuts, but the heading path is embedded with the body).
   Front matter, Hugo shortcodes and comments are stripped first. Chunk ids are hashes of
   path, strategy and span, so the same corpus always gives the same ids.
3. **Store.** Chunks and their provenance go to Postgres with a generated full-text index.
   Dense vectors (`BAAI/bge-small-en-v1.5`, 384 dimensions) go to an exact-search matrix on
   disk; at this scale exact search takes milliseconds and has no approximate-index recall loss.
4. **Retrieve.** Full-text and dense arms each return 20 candidates; reciprocal rank fusion
   merges them; a cross-encoder (`BAAI/bge-reranker-base`) rescores the top 20. Every hit keeps
   its rank at every stage.
5. **Evaluate.** `gold/dev.jsonl` holds questions with one or more supporting passages, each a
   file path plus a quote that must appear in the chunk, so one question set judges all three
   chunkers. Traps are questions the handbook does not answer. The report gives recall@k,
   coverage@k and MRR@10 per stage, latency, and the list of questions each stage missed.

Full reasoning in [docs/design.md](docs/design.md).

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
createdb marginalia                              # any Postgres 14+; MARGINALIA_DATABASE_URL overrides
marginalia fetch --commit 74bb2fbdef354f57211295638ac65cfae7c767f8
marginalia index --strategy heading+             # also: heading, fixed
marginalia check-gold --gold gold/dev.jsonl      # every quote still present at this commit
marginalia eval --gold gold/dev.jsonl            # per-stage table and reports/<gold>-<time>.json
marginalia search "how much notice do I give before taking time off?"
```

Tests: `pytest -q` (the Postgres test runs only when `MARGINALIA_TEST_DATABASE_URL` is set).
Lint: `ruff check . && ruff format --check .`.

Exit codes: `eval` exits 0 when it ran, whatever the numbers; 1 when it could not run (no
corpus, unsound gold set, unreachable database); 2 for a usage error.

## What is not here yet

Answering (a model writing a cited answer or refusing), freshness (re-index at a newer commit
and show which answers moved), a held-out question split, permission-aware retrieval and a
second corpus are planned and listed in [docs/design.md](docs/design.md). None of the numbers
above say anything about answer quality yet; they say whether the right passage was found.
