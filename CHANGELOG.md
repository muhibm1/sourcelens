# Changelog

## v0.3.2 (2026-11-09)

Held-out citations, checked once on the frozen v0.3.1 answers (replayed, no new answer calls):
56 of 61 support their sentence (0.918); 20 of 24 answers fully supported.

- `eval-citations`: a second model (Haiku; Sonnet answers) checks that each cited passage
  states its claim. dev2 0.821, dev 0.824, dev3 0.845, multi 0.88 of citations supported.
- Answer reports record the chunk ids shown to the model.
- Options measured and not adopted: `--answer-prompt precise` and `grounded`, and
  `--prune-model`; each lost correct answers on dev (dev3 0.911 to 0.870 to 0.886).

## v0.3.1 (2026-11-09)

Held-out answers, scored once: 21 of 24 cite the gold passage (0.875, from 12 of 24 in v0.2.0).

- `eval-answers --deep`: answers from deep retrieval's top ten, no separate rewrite. With
  `--model claude-sonnet-5-5`: dev2 43 of 46, dev 44 of 46, dev3 112 of 123, multi 15 of 15.
- `eval-access --deep`: the leak check through expand, pool and judge. 0 leaks and 0 of 36 gold
  passages surfaced when denied, on dev and dev2.

## v0.3.0 (2026-11-09)

Held-out, scored once: recall@5 0.958 (23 of 24, from 0.542), recall@1 0.708, recall@20 0.958.

- Deep retrieval (`sourcelens eval-deep`, `sourcelens/deep.py`): `claude-haiku-5-5` expands the
  question into three handbook-style searches and a hypothetical passage, the local BM25 and
  dense arms run each one, fusion pools the top 30, and `claude-sonnet-5-5` ranks the pool by
  which passages state the answer. recall@5 on dev 0.826 to 0.957, dev2 (asker's words) 0.500
  to 0.935, dev3 0.870 to 0.959; coverage@5 on two-passage questions 0.70 to 0.967. About 12
  seconds and two model calls a question, through the `claude` command line (`--via cli`), recorded in
  `replay/`.
- The replay record is safe to write from several threads at once.

The changes below landed between v0.2.0 and v0.3.0.

- A stricter answer prompt, now the default (`--answer-prompt strict`; `v0.2.0` keeps the old
  one): on the asker's words, wrong-passage answers 13 to 7 and refusals 4 to 10, all on
  questions whose passage was not shown; correct answers 28 to 29 (dev 40 to 41).
- Ten passages shown to the model by default (`--k 10`, was 5): with the combined search and the
  strict prompt, 32 of 46 on the asker's words, 43 of 46 on the page's, 15 of 15 two-passage.
- `gold/dev3.jsonl`: 123 more dev questions over pages no other split cites, drafted with
  `scripts/draft_gold.py` (anchors checked verbatim, a second model judges each answerable).
- The reranker's score now gets a small prior from the fused rank (`--rank-prior`, default 0.5;
  0 restores v0.2.0). Of the eleven rules `scripts/rank_variants.py` scores, it is the only one
  at the same cost never worse on dev, dev2 or dev3; recall@5 0.804 to 0.826, 0.478 to 0.500,
  0.854 to 0.870. Answers with it: dev3 103 of 123, dev2 31 of 46 (32 without it, one
  question, too few to call).
- The answer summary splits refusals by whether the gold passage was shown, so a refusal on a
  retrieval miss is no longer counted as a false refusal.

## v0.2.0 (2026-11-06)

Held-out, scored once: recall@5 0.542 (unchanged), recall@20 0.833 (from 0.583), 12 of 24
answered citing the gold passage.

- Asker-language development set (`gold/dev2.jsonl`): the same 51 questions as `dev`, rewritten
  the way a new hire types them; recall@5 0.978 to 0.304 on the same index.
- Default embedder `BAAI/bge-base-en-v1.5` and default chunker `heading+`; one `--index`
  directory per embedding model; `--batch-size` on `index`; the passage and query prefixes
  nomic-embed was trained with.
- Weighted fusion (`--arms bm25,dense:2`) and a heading-path arm, both measured and rejected.
- The model step: `answer` and `eval-answers`, with a cost estimate before any call, a replay
  record so reruns are free, refusal on traps, and code-only scoring. First run on
  `claude-haiku-5-5` through the command line (`--via cli`): with rewriting, 27 of 46
  asker-language questions answered citing the gold passage (22 without), 34 of 46 on the
  page's words, 13 of 15 two-passage questions. Every gold passage shown was cited.
- `eval-answers --combine`: the rewrite's passages interleaved with the original question's
  instead of replacing them. 28 of 46 on the asker's words, 40 of 46 on the page's words, no
  false refusals on the page's words.
- Permission-aware retrieval: a section policy, `--as <groups>` on `search` and `answer`,
  `eval-access` (zero leaks on both dev sets).
- Multi-passage set (`gold/multi.jsonl`, 15 questions) scored by coverage; `eval --split`.
- Continuous integration: lint, tests against Postgres, gold-set validity and the held-out pin.

## v0.1.0 (2026-11-05)

- Pinned corpus (624 handbook pages at one commit), three chunkers, Postgres full-text, BM25,
  exact dense search with `bge-small`, reciprocal rank fusion, `bge-reranker-base`.
- `gold/dev.jsonl` (51 questions, 5 traps) and `gold/heldout.jsonl` (28, pinned by hash,
  scored once): recall@5 0.978 on dev, 0.542 held out.
- Nine reranker configurations and a freshness command (204 of 624 pages edited in three months).
