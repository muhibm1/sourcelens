# Design: measured retrieval over a public handbook

Date: 2026-11-05. Status: v0.1.0 tagged (retrieval, its evaluation, freshness, a frozen held-out
split scored once). Answering and a second corpus are planned, not started. The held-out result
(`docs/retrieval-report.md`) set the next increment's goal: vocabulary mismatch.

## What this is, in plain words

Retrieval-augmented generation (RAG) is the pattern behind "ask questions of your documents": a
system finds the passages that answer a question, then a language model writes an answer from
those passages and cites them. The hard part is the finding. If the right passage never reaches
the model, no amount of prompting fixes it, and most RAG demos never measure whether it does.

Marginalia is a RAG system whose first deliverable is that measurement. The corpus is the GitLab
Handbook, the public internal handbook of a real company: thousands of pages of policy and
process that change every week, published under CC BY-SA 4.0. The question set is written by hand
against the corpus. Every number in the README can be reproduced from a clean checkout.

## Decisions, and why

**One corpus, a subset of it.** The handbook has about 4,700 Markdown pages. The first increment
indexes the eleven people, finance and company-policy sections (624 pages, 8.9 MB) where
questions have one right answer and where the answer changes over time. Engineering (1,300 pages)
is left for later; it would dominate the corpus and the questions.

**The corpus is pinned to a commit.** `corpus/manifest.json` records the commit, its date, the
sections and the file count. A gold set is only meaningful against the text it was written for,
so the evaluation refuses to run if an anchor no longer quotes its file.

**Three chunkers, compared, not assumed.** `fixed` (250-word windows, 50 overlap) is the
tutorial default and the baseline. `heading` cuts at headings, long sections at paragraphs, and
embeds the body alone. `heading+` makes the same cuts and embeds the heading path with the body.
The third exists because of a measured failure elsewhere: a section whose body is boilerplate
is only identifiable by its heading, which a body-only embedding never sees.

**Gold answers are chunker-agnostic.** A gold answer is a file path plus a short quote that
must appear in the chunk. That lets one question set judge all three chunkers. The cost is that
a quote has to be chosen so it does not straddle a likely chunk boundary; the `check-gold`
command verifies every quote against the corpus, and the evaluation refuses an unsound set.

**Postgres for text, exact search for vectors.** Chunks, provenance and the full-text index live
in Postgres (a generated `tsvector`, GIN-indexed, ranked with `ts_rank_cd`; this is not BM25 and
is never called that). Dense vectors are a NumPy matrix searched exactly. At eight thousand
chunks of 384 dimensions an exact dot product takes milliseconds and returns the true nearest
neighbours, so there is no approximate-index recall loss to account for in the ceiling. pgvector
was the first choice and would be the production choice at scale; it is not installed in the
build environment, and the number an approximate index would be measured against is exactly the
one this produces. Swapping the `VectorIndex` for a pgvector table is a contained change.

**Local models for retrieval.** Embeddings are `BAAI/bge-base-en-v1.5` (768 dimensions;
`bge-small` until round three, when the larger model proved to be the one retrieval lever that
moves recall on questions in the asker's words) and the reranker is `BAAI/bge-reranker-base`,
both run on CPU through ONNX. Each embedding model gets its own `--index` directory, and the
retriever reads the model name from the index, so the query is always embedded with the model
that embedded the passages. The `Embedder` also owns any prefix a model was trained with
(`search_document:` and `search_query:` for nomic-embed), because fastembed does not add them and
an index built without them is not the model being compared. Nothing is sent anywhere; retrieval
evaluation costs nothing to rerun.

**Two development sets, one held-out split.** `gold/dev.jsonl` was written by the person who
had just read the pages and reuses their vocabulary. `gold/dev2.jsonl` rewrites every one of
those questions the way a new hire types it, keeping the same answers, so the vocabulary effect
is measured on its own (round three: recall@5 0.978 to 0.304 on the same index). Both steer
changes. `gold/multi.jsonl` holds fifteen two-passage questions in the asker's words, scored by
coverage@k rather than recall@k, so the multi-hop step has a baseline. `gold/heldout.jsonl` is
pinned by hash and scored once per frozen version. The pattern
to carry to other corpora: write the dev set, then rewrite it in the asker's register before
believing any number.

**Fusion is a choice, not a default.** When the asker uses the page's words, BM25 carries
half the dev-set recall and fusing it with dense is right. When the asker does not, BM25
returns noise, and under reciprocal rank fusion that noise halves the rank of a passage only
the dense arm found and pushes it past the reranker's cutoff. Weighting the arms does not give
a middle path: at weight 2 the dense top 20 outvotes everything, which is dense-only by another
name. So `--arms` is explicit, the default fuses both, and dense-only is the documented
alternative for askers unfamiliar with the corpus. The twelve asker-language questions the best
configuration still never retrieves are all vocabulary and are the reason the model step
rewrites the question before retrieval.

**The model step is one module behind one interface.** `answer.py` holds the only language
model calls: rewrite the question into the handbook's register, then answer from numbered
passages with `[n]` citations or refuse with one exact line. A `Provider` protocol separates the
call from the logic; the real provider is the Anthropic SDK, the test provider is a fake, and a
`ReplayProvider` records every reply so a rerun replays it for free and `--replay-only` never
calls out. A second provider sends the same prompts through the `claude` command line (`--via
cli`, no tools, our system prompt); the command line adds a short preamble of its own, so its
replies are kept in a separate record and never stand in for API replies. A run prints its estimated token count and price and stops before the first call
unless `--yes` is passed, because the first rule of this project's budget is that spend is
announced before it happens. Answer quality is scored by code against the gold anchors (did a
cited passage quote the gold answer; did the traps get the refusal line), not by another model.

**Two lexical arms, one fused.** Postgres `ts_rank_cd` was the first lexical arm and lost badly
to BM25 over the same lexemes (`docs/retrieval-report.md`), so BM25 is what fusion uses and
`ts_rank_cd` is reported for comparison. BM25 is computed in Python from the lexemes Postgres
produces (`tsvector_to_array`), so both arms stem and stop-filter identically.

**Fusion by reciprocal rank.** Each arm returns its top 20; a chunk scores 1 / (60 + rank)
per arm it appears in. Scores from a full-text ranker and a cosine similarity are not on one
scale, so ranks are fused, not scores.

**Every stage is kept.** A hit carries its rank in the full-text arm, the dense arm, the fused
list and the reranked list. The evaluation reports recall@k, coverage@k and MRR@10 for each
stage, so a miss is attributed: never retrieved by either arm, retrieved but fused too low, or
fused high and reranked out. That attribution is what decides what to fix next.

**Permissions are an input to ranking, not a filter on results.** `access.py` holds a policy
from handbook section to the groups that may read it, and `Retriever.stages` takes the asker's
groups. Each arm receives the set of allowed chunk ids (the full-text arm as a path filter in
the SQL, BM25 and dense search as a mask) before it ranks anything. The alternative, filtering
the fused or reranked list, leaks in two ways: a forbidden passage that took rank 1 pushes every
allowed one down, and a page of results that comes back empty tells the asker the answer exists.
The handbook is public, so the policy is simulated and says so; what is measured is the
property, not the company. `eval-access` runs every gold question as the groups that may read
its answer and as the groups that may not, and reports authorised recall beside the number of
chunks a denied asker saw at any stage, which must be zero. Both dev sets are clean.

**Exit codes.** Running the evaluation exits 0 whatever the numbers are; exit 1 means the
evaluation could not run (no corpus, unsound gold, no database). A scheduler should alert on
the second, never the first. `eval-access --strict` is the one exception, for a CI gate: a leak
is a broken property, not a number.

## Rules carried over from earlier work

- `gold/heldout.jsonl`, once it exists, is pinned by `gold/heldout.sha256` and scored only when
  a version is frozen. It never steers a change.
- One dev run cannot read a small change. Compare two runs before believing a difference.
- Ideas that were measured and rejected are written down with their numbers, so nobody tries
  them an eleventh time.

## Planned, not built

1. v0.2.0 and the second scoring of the held-out split, with the rewrite combined with the
   original question (`--combine`, the best setting on both dev sets; see the README). Then the
   failure the answer runs exposed: when the right passage is missing, the model answers from
   neighbouring passages far more often than it refuses.
2. Latency: the reranker is 99 percent of the 4.8 s per question on a CPU. Shorter passages for
   the reranker, a smaller reranker gated by a confidence threshold, or a GPU are the routes.
3. Answering with time: every chunk carries its commit date, and two gold answers did not exist
   three months ago (`marginalia freshness`); surfacing "since when" in an answer is not built.
4. Multi-hop questions, as a later milestone on this harness; permission-aware retrieval is
   built and measured (above).
5. A second corpus, to show the harness is not tied to one dataset.
