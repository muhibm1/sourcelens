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

Measured on 2026-11-05 against 46 answerable hand-written questions (plus 5 traps) over the
GitLab Handbook at commit `74bb2fbd`. "Recall@5" is the share of questions whose answering passage
is among the five returned. Every number reproduces with `marginalia eval`; the raw runs are in
[`docs/`](docs/) and the reasoning in [docs/retrieval-report.md](docs/retrieval-report.md).

| configuration (chunker `fixed`) | recall@1 | recall@5 | recall@20 | MRR@10 | latency p50 |
| --- | --- | --- | --- | --- | --- |
| BM25 alone | 0.391 | 0.717 | 0.935 | 0.531 | 5 ms |
| dense alone (`bge-small-en-v1.5`) | 0.283 | 0.522 | 0.804 | 0.393 | 25 ms |
| BM25 + dense, fused | 0.413 | 0.804 | 0.978 | 0.573 | about 60 ms |
| fused, then `bge-reranker-base` over the top 10 | 0.652 | 0.935 | 0.978 | 0.770 | 2.9 s |
| fused, then `bge-reranker-base` over the top 20 | **0.652** | **0.978** | 0.978 | **0.791** | 5.7 s |

Three things the measurement decided, each a surprise worth reading about in the report:

- Fixed 250-word windows beat heading-based chunks after reranking (0.978 against 0.848
  recall@5). Part real (uniform passages with context suit the cross-encoder), part artefact
  (overlapping windows give a sentence two chances), both explained there.
- Postgres's own `ts_rank_cd` found the right passage within twenty for only half the questions.
  BM25 over the same stemmed words found it for 94 percent. Fusing a weak arm with a strong one
  made results worse; fusing BM25 with dense made them better.
- The reranker is almost all of the top-five gain and all of the latency. Nine reranker
  configurations were measured: nothing under a second beats fusion alone, truncating passages
  to save time is a trap (recall@5 fell to 0.609), and `ms-marco-MiniLM-L-12-v2` is the one
  middle point (0.913 in 2.3 s). Latency on a CPU is the open problem.
- A third of these pages were edited in three months (`marginalia freshness`), and two gold
  answers did not exist in the handbook three months ago. The index carries the commit date on
  every chunk; answering with it is not built yet.

Latency figures are from a four-core CPU container with no GPU.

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
   coverage@k and MRR@10 per stage, latency per stage, and the list of questions each stage
   missed. Two lexical arms are computed, Postgres `ts_rank_cd` and BM25 over the same lexemes;
   only BM25 is fused, and `ts_rank_cd` stays in the report as the comparison.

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

Indexing embeds every chunk once (about 7 chunks a second on four CPU cores; 8,000 chunks is
about 18 minutes). Vectors are cached by text, so re-chunking re-embeds only what changed.

Exit codes: `eval` exits 0 when it ran, whatever the numbers; 1 when it could not run (no
corpus, unsound gold set, unreachable database); 2 for a usage error.

## What is not here yet

Answering (a model writing a cited answer or refusing), freshness (re-index at a newer commit
and show which answers moved), a held-out question split, permission-aware retrieval and a
second corpus are planned and listed in [docs/design.md](docs/design.md). None of the numbers
above say anything about answer quality yet; they say whether the right passage was found.
