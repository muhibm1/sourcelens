# Retrieval report: where the right passage is found, and where it is lost

Date: 2026-11-05. Corpus: GitLab Handbook at commit `74bb2fbd` (2026-11-04), eleven people, finance
and company sections, 624 pages. Gold set: `gold/dev.jsonl`, 51 questions (46 scored, 5 traps),
sha256 `921dabb4…`. Every run here reproduces with `sourcelens eval --gold gold/dev.jsonl` on a clean
checkout; the raw JSON of each run is beside this file.

## The plain version

Update, 2026-11-09 (v0.3.0). The gap described below is now closed by deep retrieval (round
five): a model rewrites the question into the handbook's words before the search and reads the
pooled passages after it. The right passage is in the top five for 23 of 24 held-out questions
(0.958, from 0.542) and 43 of 46 asker-language questions (0.935, from 0.500), at about 12
seconds a question. The rest of this section is the v0.1.0 picture, kept as it was written.

Retrieval is the step where a question is turned into the handful of passages a model will read.
If the passage that holds the answer is not among them, the answer will be wrong or made up,
whatever the model does afterwards. So the first thing to know about any question-answering
system is: for questions we know the answer to, how often does the right passage come back, and
in which of the top five spots?

On the development questions, with the best configuration measured so far, the right passage is
in the top five for 45 of 46 (recall@5 0.978) and in first place for 30. On a held-out set
written afterwards in a new hire's own words, the same system finds it for 13 of 24 (recall@5
0.542). The second number is the honest one, and the gap between them is this report's main
finding: the system is good at questions that use the handbook's vocabulary and much weaker at
questions that do not. Three earlier findings still stand:

1. **Plain fixed-size windows beat heading-based chunks**, once a reranker is applied. The
   tutorial default won. The reason is partly real and partly an artefact of how the gold set
   counts a hit; both are explained below.
2. **Postgres's built-in full-text ranking is not good enough on its own.** It found the right
   passage within twenty candidates for only half the questions. A BM25 ranking over the very
   same stemmed words found it for over nine in ten. The dense (meaning-based) arm and BM25
   together, fused, lose almost nothing.

Latency is the open problem: about six seconds a question in this run, nearly all of it the
reranker on a four-core CPU with no GPU. The retrieval arms themselves take tens of milliseconds.
A smaller reranker over fewer candidates is measured in the next section.

## Terms, once

- **Chunk**: a passage the index stores and returns. Pages are cut into chunks three ways:
  `fixed` (250-word windows, 50 words of overlap), `heading` (one chunk per heading section,
  long ones split at paragraphs, list items and table rows), `heading+` (same cuts; the heading
  path is added to the text that is embedded, not to the text that is cited).
- **Arm**: one way of ranking chunks for a question. `fulltext` is Postgres `ts_rank_cd`;
  `bm25` is Okapi BM25 over the same Postgres lexemes; `dense` is cosine similarity of
  `bge-small-en-v1.5` embeddings, searched exactly.
- **Fused**: the `bm25` and `dense` top-20 lists merged by reciprocal rank (1 / (60 + rank)).
- **Reranked**: the fused top 20 rescored by a cross-encoder (`bge-reranker-base`) that reads
  question and passage together.
- **recall@k**: share of questions with a gold passage in the top k. **coverage@k**: share of
  each question's gold passages found (differs from recall only for multi-passage questions).
  **MRR@10**: average of 1 / rank of the first gold passage, zero if past ten.

## Run 3: chunker v2, three chunkers, `bge-reranker-base` over the top 20

Chunker v2 splits long numbered lists at items and long tables at rows (the header rows are
embedded with each row group so the columns keep their meaning). It was prompted by run 1, where
a 4,656-character list on the communication page held two gold passages that the embedding model
never saw: `bge-small` reads 512 tokens, about 2,000 characters, and ignores the rest.

| chunker | stage | r@1 | r@3 | r@5 | r@10 | r@20 | MRR@10 | missed at 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fixed | fulltext | 0.196 | 0.283 | 0.326 | 0.457 | 0.587 | 0.259 | 19 |
| fixed | bm25 | 0.391 | 0.674 | 0.717 | 0.826 | 0.935 | 0.531 | 3 |
| fixed | dense | 0.283 | 0.435 | 0.522 | 0.696 | 0.804 | 0.393 | 9 |
| fixed | fused | 0.413 | 0.652 | 0.804 | 0.935 | 0.978 | 0.573 | 1 |
| **fixed** | **reranked** | **0.652** | **0.913** | **0.978** | 0.978 | 0.978 | **0.791** | 1 |
| heading | fulltext | 0.152 | 0.217 | 0.326 | 0.391 | 0.478 | 0.220 | 24 |
| heading | bm25 | 0.239 | 0.435 | 0.565 | 0.696 | 0.913 | 0.369 | 4 |
| heading | dense | 0.304 | 0.630 | 0.696 | 0.826 | 0.848 | 0.478 | 7 |
| heading | fused | 0.457 | 0.717 | 0.848 | 0.935 | 0.957 | 0.613 | 1 |
| heading | reranked | 0.543 | 0.783 | 0.826 | 0.913 | 0.957 | 0.686 | 1 |
| heading+ | fulltext | 0.152 | 0.217 | 0.326 | 0.391 | 0.500 | 0.219 | 23 |
| heading+ | bm25 | 0.239 | 0.435 | 0.565 | 0.696 | 0.913 | 0.369 | 4 |
| heading+ | dense | 0.348 | 0.674 | 0.783 | 0.826 | 0.870 | 0.516 | 6 |
| heading+ | fused | 0.435 | 0.674 | 0.804 | 0.891 | 0.957 | 0.579 | 1 |
| heading+ | reranked | 0.543 | 0.804 | 0.848 | 0.913 | 0.957 | 0.689 | 1 |

Raw: `run-v2-bge-reranker-base-k20.json`. Latency p50 about 5.7 s per question for every chunker,
on four CPU cores with the embedding of the three chunk sets finished (no other load).

### Reading it

**The ceiling is high.** With BM25 and dense fused, 45 of 46 questions have a gold passage in the
top 20 for every chunker. The one that never arrives (`ppl-05`, "who do I report harassment to")
is a sentence inside the anti-harassment policy's introduction that both arms rank below
twenty other passages about reporting and harassment; no reranker can recover a passage that is
not in its pool. The loss that remains is therefore almost entirely the cut from 20 to 5, and
that is the reranker's job.

**Fixed windows win after reranking, for two reasons.** The real one: windows are uniform in
size and carry surrounding context, so the cross-encoder sees the sentence and its neighbours,
while a heading chunk can be a lone paragraph or a sliver of a split list. The artefact: fixed
windows overlap by 50 words, so most sentences live in two chunks and have two chances to land in
the top five. Coverage@5 for `fixed` (0.967) sits below its recall@5 (0.978) for exactly this
reason on the multi-passage question. A gold rule that credits a passage once per question,
whichever chunk carries it, is already in place (`matches` returns per-answer hits), but a fair
comparison of chunkers should also report hits per distinct answer, which this one does.

**Heading-path embedding (`heading+`) helps the dense arm and nothing else.** Dense recall@5
goes from 0.696 to 0.783 by adding the heading path to what is embedded. BM25 is unchanged
because the heading path was already in the full-text index for both. After fusion and reranking
the two heading chunkers end within one question of each other.

**Postgres `ts_rank_cd` is a poor lexical arm on its own.** It misses 19 to 24 questions at depth
20 where BM25 over the same lexemes misses 3 or 4. `ts_rank_cd` rewards cover density and does
not discount words that appear in most chunks ("team", "GitLab", "members") or long chunks that
simply contain more words. It stays in the report as the comparison; it is not fused.

**The reranker is the whole latency budget and most of the top-five gain.** Fusion alone puts
the right passage in the top five for 80 to 85 percent of questions; the reranker takes `fixed`
to 98 percent and lifts first-place hits from 19 to 30 of 46. It also costs roughly five seconds
a question on this CPU. That trade is the next thing to measure, below.

## Run 1 and run 2: chunker v1, `heading+` only (kept for the record)

Before lists and tables were split: recall@5 after reranking 0.761 (run 1, rerank 20; run 2,
rerank 10, same 0.761; raw `run-v1-rerank20.json`, `run-v1-rerank10.json`). Run 1 had no BM25
arm: fusing the dense arm with `ts_rank_cd` alone *lowered* recall@5 from 0.739 (dense) to 0.609
(fused), because a weak arm's votes dilute a strong one's. Adding BM25 and fusing with it instead
took fused recall@20 to 0.913. Chunker v2 then moved `heading+` reranked recall@5 from 0.761 to
0.848 on the same questions.

## Run 4: a small reranker over the top 10

Two cheaper configurations against run 3's `fixed` + `bge-reranker-base` over 20 (recall@5
0.978, recall@1 0.652, about 5.7 s a question):

| configuration | r@1 | r@3 | r@5 | r@10 | MRR@10 | p50 latency | raw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fused only, no reranker | 0.413 | 0.652 | 0.804 | 0.935 | 0.573 | about 60 ms | run 3 |
| `ms-marco-MiniLM-L-6-v2` over top 10 | 0.457 | 0.630 | 0.826 | 0.935 | 0.602 | 0.64 s | `run-v2-minilm-k10.json` |
| `bge-reranker-base` over top 10 | 0.652 | 0.870 | 0.935 | 0.935 | 0.770 | 2.9 s | `run-v2-bge-reranker-base-k10.json` |
| `bge-reranker-base` over top 20 | 0.652 | 0.913 | 0.978 | 0.978 | 0.791 | 5.7 s | `run-v2-bge-reranker-base-k20.json` |

Per stage, measured on `fixed` with no reranker (p50 over the 46 questions; four CPU cores):
Postgres full-text 32 to 36 ms, BM25 4 to 5 ms, dense (query embedding plus exact search over
5,124 vectors) 18 to 29 ms. Start-up, which builds the BM25 index from Postgres and loads the
embedding model, is about 2 s and happens once.

Reading it: the small reranker is ten times faster and adds almost nothing; on `heading` and
`heading+` it made the top five slightly *worse* than fusion alone. The base reranker is where
the quality is, and its cost is linear in the number of passages it reads: halving the pool
halves the time and gives up two of the forty-six questions at rank five. Nothing here is
milliseconds-fast with a reranker on a CPU. The routes to a fast system that keeps the gain are
known and unmeasured: a GPU or an ONNX int8 build of the reranker, reranking fewer and shorter
passages (the `heading` chunkers are shorter than `fixed` windows and should rerank faster), or
a dense model strong enough to need no reranker. Those are the next experiments, in that order.

## Run 5: five more reranker configurations, chunker `fixed`

Measured after run 4, same questions, no other load. Raw: `jina-turbo-k20.json`,
`minilm-l12-k20.json`, `bge-base-k20-600chars.json`, `bge-v2-m3-int8-k20.json`,
`bge-v2-m3-int8-k10.json`. The fused-only and `bge-reranker-base` rows repeat run 3 and run 4
for comparison.

| reranker | passages read | r@1 | r@3 | r@5 | r@10 | MRR@10 | rerank p50 | total p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| none (fused only) | 0 | 0.413 | 0.652 | 0.804 | 0.935 | 0.573 | 0 | about 60 ms |
| `ms-marco-MiniLM-L-6-v2` | 10 | 0.457 | 0.630 | 0.826 | 0.935 | 0.602 | about 0.6 s | 0.64 s |
| `jina-reranker-v1-turbo-en` | 20 | 0.478 | 0.717 | 0.848 | 0.935 | 0.625 | 1.8 s | 1.8 s |
| `ms-marco-MiniLM-L-12-v2` | 20 | 0.500 | 0.696 | 0.913 | 0.978 | 0.648 | 2.3 s | 2.3 s |
| `bge-reranker-base`, first 600 chars only | 20 | 0.391 | 0.609 | 0.609 | 0.804 | 0.510 | 2.3 s | 2.3 s |
| `bge-reranker-base` | 10 | 0.652 | 0.870 | 0.935 | 0.935 | 0.770 | 2.8 s | 2.9 s |
| `bge-reranker-base` | 20 | 0.652 | 0.913 | 0.978 | 0.978 | 0.791 | 5.7 s | 5.7 s |
| `bge-reranker-v2-m3-int8` | 10 | 0.674 | 0.891 | 0.935 | 0.935 | 0.780 | 3.8 s | 3.9 s |
| `bge-reranker-v2-m3-int8` | 20 | 0.674 | 0.935 | 0.957 | 0.978 | 0.794 | 9.5 s | 9.6 s |

What this settles:

- **Truncating passages to speed up the reranker is a trap.** Cutting each 250-word window to
  its first 600 characters halved the time and took recall@5 from 0.978 to 0.609, *below fusion
  alone*: the answering sentence is usually not at the start of a window, and a reranker that
  cannot see it confidently demotes the right passage. If the reranker is to read less, the chunks
  themselves must be shorter, not clipped on the way in.
- **Bigger is not better here.** The 568 MB int8 multilingual reranker is slower than the base
  model and no better in the top five; it wins only at rank one. The 33 MB MiniLM-L-6 is fast
  and useless. MiniLM-L-12 is the one real middle point: 0.913 recall@5 in 2.3 s.
- **On a four-core CPU there is no configuration under one second that beats fusion alone by
  more than two questions.** The honest options for a served system are: fusion only at about
  60 ms (0.804), MiniLM-L-12 at 2.3 s (0.913), or the base reranker at 5.7 s (0.978). Getting the
  last of those into a fraction of a second needs a GPU, or a different idea: rerank fewer,
  shorter chunks (`heading` chunks average 850 characters against about 1,500 for `fixed`, but a
  split list item carries less context), or a dense model good enough to retire the reranker.
  Both are measurable with the harness as it stands; neither has been.

## Held-out split, scored once for v0.1.0: the number that matters most

`gold/heldout.jsonl` holds 28 questions (24 scored, 4 traps) written after the system was built,
in the words a new hire would use rather than the page's own: "my kid was born last month" for
the parental leave page, "the former-employees Slack channel" for `#gitlab-alumni`, "a rival's
product" for the competitor guidelines. It is pinned by hash, the `eval` command refuses it
without `--frozen <version>`, and it was scored exactly once, after `v0.1.0` was tagged. Raw:
`heldout-v0.1.0.json`.

| chunker | stage | r@1 | r@5 | r@10 | r@20 | MRR@10 |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | bm25 | 0.167 | 0.375 | 0.417 | 0.625 | 0.245 |
| fixed | dense | 0.208 | 0.292 | 0.458 | 0.583 | 0.260 |
| fixed | fused | 0.208 | 0.542 | 0.583 | 0.583 | 0.351 |
| fixed | reranked (`bge-reranker-base`, 20) | 0.375 | 0.542 | 0.542 | 0.583 | 0.438 |
| heading+ | bm25 | 0.125 | 0.375 | 0.458 | 0.625 | 0.239 |
| heading+ | dense | 0.333 | 0.500 | 0.542 | 0.625 | 0.386 |
| heading+ | fused | 0.292 | 0.583 | 0.708 | 0.792 | 0.408 |
| heading+ | reranked (`bge-reranker-base`, 20) | 0.208 | 0.500 | 0.667 | 0.792 | 0.339 |

**Recall@5 falls from 0.978 on the dev set to 0.542 on the held-out set.** That gap is the most
important measurement in this report, and it would have stayed hidden without a split written
in different words. Three things it says:

1. **The dev set was easy because its author had just read the pages.** Its questions reuse the
   handbook's vocabulary ("probation period", "referral bonus", "co-working day pass"), which is
   exactly what lexical search and a small embedding model are good at. Real askers do not know
   the page's words; that is why they are asking.
2. **The loss is upstream, in recall, where the reranker cannot help.** On `fixed`, five of the
   24 answers never enter either arm's top 20 (`h-04` Compass, `h-06` scorecards, `h-11` merge
   requests before leaving, `h-14` writing in English, `h-20` the org chart), and five more sit
   between rank 25 and 35 of the fused list. A reranker reorders what it is given; it cannot
   summon a passage from rank 30.
3. **The reranker's gain on dev did not transfer.** On `heading+` it made things worse: three
   gold passages at fused rank 1 or 2 (`h-07`, `h-08`, `h-09`) were pushed to 9, 11 and 20.
   Paired with question wording that no longer echoes the passage, the cross-encoder preferred
   passages that sounded like the question over the one that answered it.

The ceiling study on dev was right about the mechanics and wrong about the size of the problem.
What to do next follows directly, and none of it needs a model call: write a second development
set in asker's language (the held-out set stays frozen for scoring `v0.2.0`), then measure the
levers that attack vocabulary mismatch at the retrieval stage, in this order: a larger embedding
model (`bge-base`, `e5-base`), query expansion from the handbook's own glossary and page titles,
and fusing a third arm over heading paths alone. Each is one `eval` run on a new dev set.

## Held-out split, scored once for v0.2.0

Raw: `heldout-v0.2.0.json`, `answers-heldout-v0.2.0.json`. Version v0.2.0 (`heading+`,
`bge-base`, BM25 and dense fused, reranked; answers on `claude-haiku-5-5` with the rewrite
combined with the original question) was frozen and the 28-question held-out split scored once,
after every choice in this report had been made on the dev sets.

| stage | recall@5 v0.1.0 | recall@5 v0.2.0 | recall@20 v0.1.0 | recall@20 v0.2.0 |
| --- | --- | --- | --- | --- |
| dense | 0.292 | 0.542 | 0.583 | 0.708 |
| fused | 0.542 | 0.583 | 0.583 | 0.833 |
| reranked | 0.542 | 0.542 | 0.583 | 0.833 |

Answers: 12 of 24 cited the gold passage, every one of them a case where it was among the five
shown; 4 refused and 8 answered from other passages when it was not. Combining the rewrite gave
0.500 retrieval against 0.542 for the question alone, the opposite of both dev sets. Two of the
four held-out traps were answered with citations that do address the question (statutory
vacation by country, the video-call dress code), so, like `trap-02` in dev, they look answerable;
the pinned split is not edited.

What it says. The work since v0.1.0 fixed the problem it was aimed at: ten of 24 held-out
answers never reached the reranker's pool then, four do not now. It did not move the top five,
because the reranker places what the pool gained no better than before, and the rewrite gain
measured on dev2 did not carry over. Both are observations, not inputs: the next change is
chosen on the dev sets, and this split waits for the next frozen version.

## Round three: a second dev set in the asker's words, a larger embedder, weighted fusion

The held-out result said the system fails when a question does not use the page's words. To work
on that without touching the frozen held-out split, `gold/dev2.jsonl` takes the 51 dev questions
and rewrites each one the way a new hire types it, keeping the same answer passages: "proof of
purchase" for receipt, "move abroad and keep my job" for relocation, "hold it against me" for
retaliation, "HR rules" for people policies. Same answers, different vocabulary, so any change in
the numbers is the vocabulary alone. Every run below reranks with `bge-reranker-base` over 20.

| embedder | chunker | arms fused | dev r@5 | dev2 r@5 | dev2 r@1 | dev2 dense r@20 | raw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bge-small | fixed | bm25 + dense | 0.978 | 0.304 | 0.152 | 0.543 | `dev2-small-fixed-hybrid.json` |
| bge-small | fixed | bm25 + dense + headings | | 0.217 | 0.130 | 0.543 | run on 2026-11-05, `reports/` |
| bge-small | fixed | dense only | | 0.348 | 0.174 | 0.543 | `reports/` |
| bge-small | heading+ | bm25 + dense | 0.848 | 0.435 | 0.239 | 0.630 | `dev2-small-headingplus-hybrid.json` |
| bge-small | heading+ | bm25 + dense + headings | | 0.413 | 0.217 | 0.630 | `dev2-small-headingplus-3arms.json` |
| bge-small | heading+ | bm25 + dense, rerank 40 | | 0.391 | 0.239 | 0.630 | `dev2-small-headingplus-hybrid-k40.json` |
| bge-small | heading+ | dense only | | 0.457 | 0.261 | 0.630 | `dev2-small-headingplus-dense.json` |
| bge-base | fixed | bm25 + dense | 0.978 | 0.370 | 0.152 | 0.652 | `dev2-base-fixed-hybrid.json` |
| bge-base | fixed | dense only | 0.826 | 0.413 | 0.196 | 0.652 | `dev2-base-fixed-dense.json` |
| bge-base | fixed | bm25 + dense weighted 2 (or 3) | 0.826 | 0.413 | 0.196 | 0.652 | `dev2-base-fixed-dense-weight2.json` |
| bge-base | heading+ | bm25 + dense | 0.804 | 0.478 | 0.217 | 0.739 | `dev2-base-headingplus-hybrid.json` |
| bge-base | heading+ | dense only | 0.717 | **0.543** | 0.196 | **0.739** | `dev2-base-headingplus-dense.json` |
| nomic-embed-text-v1.5, no prefixes | heading+ | bm25 + dense | 0.783 | 0.413 | 0.217 | 0.696 | run on 2026-11-05, `reports/` |
| nomic-embed-text-v1.5, no prefixes | heading+ | dense only | 0.674 | 0.478 | 0.196 | 0.696 | `reports/` |
| nomic-embed-text-v1.5 | heading+ | bm25 + dense | 0.804 | 0.457 | 0.196 | **0.739** | `dev2-nomic-headingplus-hybrid.json` |
| nomic-embed-text-v1.5 | heading+ | dense only | 0.739 | 0.457 | 0.174 | **0.739** | `dev2-nomic-headingplus-dense.json` |
| nomic-embed-text-v1.5 | heading+ | dense only, no reranker | 0.783 | **0.543** | 0.239 | **0.739** | same file, `dense` stage |

Five findings.

1. **The vocabulary alone takes recall@5 from 0.978 to 0.304.** Same passages, same index, same
   reranker; only the wording changed. The held-out gap was not an artefact of who wrote the
   questions. The dev2 set is harder than the held-out set (0.542) because every question was
   deliberately written away from the page's words; real askers land somewhere between.
2. **A keyword arm with nothing to find does active harm.** BM25 recall@20 is 0.196 on dev2
   (`fixed`). In reciprocal rank fusion a passage only the dense arm found scores 1/(60+r) while
   passages the BM25 arm also lists score twice, so the gold passage's rank roughly doubles:
   `exp-02` dense 14, fused 27, past the reranker's cutoff of 20. Dropping BM25 lifts dev2 from
   0.304 to 0.348 on `fixed` and 0.435 to 0.457 on `heading+`, and costs 0.15 on dev, where the
   questions do use the page's words and BM25 earns its place. The third arm over heading paths
   alone makes the same problem worse (0.217) and is withdrawn.
3. **Weighting the arms is not a middle path.** `--arms bm25,dense:2` behaves exactly like dense
   only, on both sets, and so does weight 3. With rank-based fusion a weight above about 1.5
   lets the dense top 20 outvote everything; below it BM25 dominates. There is no setting that
   keeps BM25's dev gains and dense's dev2 gains at the same time. Reranking a deeper pool (40)
   recovers two more answers into the pool but the reranker places them worse (0.391 against
   0.435), so the pool size is not the lever either.
4. **A larger embedder is the one lever that moves the ceiling.** `bge-base-en-v1.5` (768
   dimensions, about 110M parameters) lifts dense recall@20 on dev2 from 0.543 to 0.652 (`fixed`)
   and 0.630 to 0.739 (`heading+`), and with it the best reranked recall@5 from 0.457 to 0.543.
   Dense search stays at about 30 ms; the cost is index time (about 2.5 hours for two chunkers on
   four CPU cores, with the vector cache making a re-index cheap) and 0.17 of dev recall@5 when
   BM25 is dropped. `heading+` beats `fixed` under every dense-leaning configuration because a
   heading-scoped chunk is closer to one idea than a 250-word window.
5. **The twelve answers the best configuration never sees are all vocabulary.** On bge-base
   `heading+`, 12 of 46 gold passages are outside the dense top 20 on dev2. Reading them: "the
   original paperwork" for receipt, "put her dinner on my own claim" for expensing on behalf of a
   manager, "move abroad" for relocation, "comments that make me uncomfortable" for harassment,
   "reply to Slack in the evening" for working hours. No reranker, fusion weight or pool size
   touches these; they need the query rewritten into the page's register before retrieval, or an
   embedder trained on exactly this gap. Rewriting needs a language model call and is the first
   step of this project that spends API credit; it is costed in the README's "not here yet".
6. **A second embedder with a longer window reaches the same ceiling, and the reranker then
   gives part of it back.** `nomic-embed-text-v1.5` (768 dimensions, an 8,192-token window, so no
   chunk here is truncated) was scored twice. The first index was built the way fastembed serves
   the model, with no prefixes, and lost to bge-base on both sets (dev2 dense recall@20 0.696).
   The model card says the `search_document:` and `search_query:` prefixes are required; the
   second index adds them (the `Embedder` now owns them per model) and dense recall@20 on dev2
   rises to 0.739, exactly bge-base's figure, with the same twelve answers missed. Two things
   differ. On dev2 nomic's own dense ranking is the best first-stage ranking in this report
   (recall@5 0.543 before any reranker, 50 ms), and the cross-encoder then lowers it to 0.457,
   where on bge-base it raised 0.457 to 0.543: the pools hold the same answers in a different
   order, and the reranker's top five depends on which neighbours came with them. Four questions
   separate those numbers, which on 46 questions is not a verdict for either model. On dev, with
   the page's words, nomic fused and reranked gives 0.804, the same as bge-base. So the second
   embedder confirms the ceiling rather than moving it, and leaves one option worth knowing:
   nomic dense with no reranker gives dev 0.783 and dev2 0.543 in about a tenth of a second per
   question against 4.8 seconds, the same asker-language recall as the best reranked
   configuration at a fiftieth of the latency. Index time at batch size 1 (the only size that fits
   the 8k window in 16 GB) was 27 minutes for the one chunker.

Two smaller measurements from the same round. Reranking the top 10 instead of 20 on `bge-base`
`heading+` gives dev 0.826 and dev2 0.435 (against 0.804 and 0.478 at 20): the shallower pool helps
when the gold passage is already near the top and hurts when it is not, which is the asker-language
case; the latency it saves could not be measured cleanly because the runs shared the CPU with an
indexing job. And a count worth knowing: 414 of 8,154 `heading+` chunks (5 percent) and 681 of
5,124 `fixed` chunks (13 percent) embed more than 2,000 characters, which `bge` truncates at about
512 tokens; the longest is a 10,968-character single-paragraph page. No gold answer in either set
sits in one of those chunks, so splitting them would not change a number here and is deferred
rather than done.

The configuration going forward is `bge-base` with `heading+` chunks and both arms fused (dev
0.804, dev2 0.478, 4.8 s per question on CPU): it gives up 0.17 on dev against the v0.1.0 default
to gain 0.17 on the questions people actually ask, and keeps BM25 for the questions that quote
the page. Dense only is the alternative when the askers are known to be unfamiliar with the
corpus, and nomic dense without a reranker is the alternative when latency matters more than
the dev-set recall it gives up. Nothing here was scored against the held-out split, which stays
frozen until v0.2.0.

## Permissions: a denied asker never sees a forbidden passage, at any stage

Raw: `access-dev-base-headingplus.json`, `access-dev2-base-headingplus.json`. The policy in
`access.py` gives six of the eleven sections an audience (finance to finance and managers,
total-rewards and hiring to people and managers, people-group to people, leadership to managers,
legal to legal); the other five are readable by everyone. For each scored question the
evaluation runs three times on `bge-base` `heading+` fused and reranked: with no filter, as an
asker in every group that may read the answer's page, and as an asker in every group that may
read none of them (36 of 46 questions have such an asker; the other ten are answered from a
public section).

| gold set | recall@5, no filter | recall@5, authorised | chunks leaked to a denied asker, all stages | gold passages surfaced when denied |
| --- | --- | --- | --- | --- |
| dev | 0.804 | 0.826 | 0 | 0 of 36 |
| dev2 | 0.478 | 0.543 | 0 | 0 of 36 |

Two readings. The leak count is zero because the allowed set is an input to every arm, not a
filter on the output: the full-text arm carries it as a path predicate in the SQL, BM25 and the
dense search as a mask before the top 20 is taken. A filter applied after fusion would have
passed this test on the gold passage too, but every forbidden chunk that took a rank would have
pushed an allowed one down, and a question whose only answers are forbidden would have come back
empty, which tells the asker the page exists. Second, authorised recall is higher than
unfiltered (one question on dev, a net three on dev2) because the filter removes competitors:
`com-02` and `co-01` are answered from public sections and lose nothing by never seeing finance
or legal passages. One dev2 question (`ppl-09`) drops out of the top five under the filter; the
reranker reorders a smaller pool differently. The policy is simulated, since the handbook is
public, and the evaluation measures the property rather than any real company's rules.

## Multi-passage questions: coverage, not just recall

Raw: `multi-base-headingplus-hybrid.json`, `multi-base-headingplus-dense.json`,
`multi-base-fixed-hybrid.json`. The dev sets have one two-passage question; a question that
needs two passages is where recall@k stops being the right number, because finding one of the
two counts as a hit. `gold/multi.jsonl` holds fifteen such questions written in the asker's
words, each with two anchors, two of them across different pages (promotion raise plus interim
bonus; conference travel under the expense policy plus the learning fund's rule that travel is
claimed separately). Coverage@5 is the share of a question's passages in the top five, averaged.

| configuration (`bge-base`) | recall@5 | coverage@5 | both passages in the top 5 | MRR@10 |
| --- | --- | --- | --- | --- |
| heading+, bm25 + dense, reranked | 0.800 | 0.700 | 9 of 15 | 0.621 |
| heading+, dense only, reranked | 0.867 | 0.700 | 9 of 15 | 0.630 |
| fixed, bm25 + dense, reranked | 0.733 | 0.633 | 8 of 15 | 0.573 |

Three readings. Nine of fifteen questions get both passages into the five the model would see;
three get one, three get neither in the top five. The fused list is again worse than the dense
arm alone at rank 3 (0.533 against 0.733 on `heading+`) for the reason given in round three, and
the reranker closes the gap. The two cross-page questions are the hard ones: `m-10` (promotion
raise and interim bonus) is at rank 23 after reranking and `m-05` (the learning fund's yearly cap
and its approval tiers, two sections of one long page) at rank 36, because a single query carries
both halves of the question and each passage answers only one half. That is the case for
decomposing a question into two retrievals, which is the multi-hop milestone, and the baseline
it will be measured against. The set is small; a one-question change is 0.067.

The cheapest form of that decomposition was tried without a model: `eval --split` cuts a
question at "and" followed by a question word (`clauses()` in `retrieve.py`; "desk and chair"
and "family and friends" stay whole), retrieves each part on its own, reranks each part against
its own clause, and interleaves the lists rank by rank. Raw:
`multi-base-headingplus-hybrid-split.json`, `dev2-base-headingplus-hybrid-split.json`,
`dev-base-headingplus-hybrid-split.json`.

| gold set | recall@5 whole | recall@5 split | coverage@5 whole | coverage@5 split | recall@20 whole | recall@20 split |
| --- | --- | --- | --- | --- | --- | --- |
| multi | 0.800 | 0.800 | 0.700 | 0.667 | 0.867 | 1.000 |
| dev2 | 0.478 | 0.457 | | | 0.717 | 0.609 |
| dev | 0.804 | 0.804 | | | 0.891 | 0.913 |

It does what it was built for and no more. The two cross-page questions move from ranks 36 and
23 to 2 and 9, and every multi-passage answer is now within the top 20; but coverage@5 does not
rise, because five slots shared between two parts leave each part two or three, and a question
whose two passages sat together on one page (`m-06`, 9 to 18; `m-04`, 5 to 8) is split into two
weaker queries. On dev2 one question is lost and recall@20 falls, since several asker-language
questions contain an "and" that joins one thought rather than two. Latency doubles on a split
question (two rerank passes). So splitting is kept as an option and not made the default: the
gain is in the pool, and the pool only pays off when the answer step reads more than five
passages or answers each part separately, which is the model-side half of the multi-hop step.

## Freshness: what three months of edits do to the index and the questions

`sourcelens freshness --commit <sha>` fetches another commit of the same sections and compares
pages, chunk texts and gold answers. Against the pinned commit of 2026-11-04:

| compared with | pages edited | pages added / removed | chunk texts that differ (`fixed`) | gold answers that do not exist at the other commit |
| --- | --- | --- | --- | --- |
| 2026-11-05 (one day later) | 0 of 624 | 0 / 0 | 0 of 5,124 | none |
| 2026-10-04 (one month earlier) | 140 of 624 | 4 / 4 | 835 of 5,145 | `ppl-04` |
| 2026-08-05 (three months earlier) | 204 of 624 | 8 / 8 | 1,368 of 5,125 | `ppl-04`, `h-04` |

Raw: `freshness-*.json`. Two readings. First, a third of these pages changed in three months, so
an index built once and left alone is answering from stale text within weeks; the vector cache
keyed by text means a monthly re-index embeds about 800 chunks (two minutes), not 5,000. Second,
two gold answers are genuinely time-bound: the relocation approval rule (`ppl-04`) and the move
of learning-budget requests from issues to Compass (`h-04`) were not in the handbook three months
ago. A question-answering system that cannot say *when* an answer became true will give last
quarter's policy with the same confidence as this quarter's. Carrying the commit date on every
chunk, which the index already does, is the start of fixing that; answering with it is not built.

## Round four: the step from the pool to the top five

Raw: `rank-variants.txt`, `dev2-rank-prior.json` (the new default run end to end); rerun with
`scripts/rank_variants.py`. The v0.2.0 held-out result
showed the loss sitting between the top 20 (0.833) and the top 5 (0.542). This round asked
whether a different reordering rule closes that gap, chosen on the two dev sets only.
`bge-reranker-base` scored everything fusion pools (up to 40 passages) once, and eleven rules
were scored on that same output. One question is 0.022 on either set.

| rule | dev r@5 | dev r@10 | dev2 r@5 | dev2 r@10 |
| --- | --- | --- | --- | --- |
| fused, no reranker | 0.804 | 0.870 | 0.348 | 0.500 |
| rerank top 20 (current default) | 0.804 | 0.870 | 0.478 | 0.587 |
| rerank top 10 | 0.826 | 0.870 | 0.435 | 0.500 |
| rerank top 30 | 0.848 | 0.913 | 0.457 | 0.609 |
| rerank top 40 | 0.848 | 0.913 | 0.413 | 0.630 |
| RRF of reranked and fused, fused weight 1 | 0.870 | 0.935 | 0.435 | 0.652 |
| RRF of reranked and dense, dense weight 0.5 | 0.739 | 0.826 | 0.565 | 0.652 |
| reranker score minus 0.5 log(fused rank) | 0.870 | 0.913 | 0.457 | 0.630 |

What it said on two sets. No rule won on both. Every rule that gained on one set lost on the
other, or moved one to three questions, within what 46 questions can tell apart. Letting dense
vote again helps the asker's wording by four questions and costs the page's wording three.

### A third dev set, to tell the rules apart

`gold/dev3.jsonl`, 123 questions, made with `scripts/draft_gold.py`:

1. 159 pages sampled with a fixed seed, in proportion to each handbook section's size, from the
   pages no other split cites (held-out included), so the set adds pages instead of repeating
   them.
2. A model (`claude-sonnet-5-5`) read each page and wrote one question in a new hire's words,
   told not to reuse the page's terms, plus the exact words that answer it.
3. Dropped: 20 drafts whose anchor was not verbatim in the page, under eight words, or shared
   more than half the question's words; then 16 more that a second model (`claude-haiku-5-5`),
   reading only the question and the text around the anchor, did not judge answerable and
   worth asking.

What it is and is not. It is three times the size of dev2 and covers 123 pages the other sets
never touch. It is easier than dev2: BM25 alone finds 0.683 at recall@5 against 0.130, so its
wording sits much closer to the page's than a real asker's, even though the drafting prompt
asked otherwise. It measures ordering well and vocabulary mismatch poorly. One question is
0.008 on it.

| rule | dev r@5 / r@10 | dev2 r@5 / r@10 | dev3 r@5 / r@10 | reranker reads |
| --- | --- | --- | --- | --- |
| rerank top 20 (v0.2.0) | 0.804 / 0.870 | 0.478 / 0.587 | 0.854 / 0.927 | 20 |
| rerank top 20, score less 0.5 log(fused rank) | 0.826 / 0.870 | 0.500 / 0.609 | 0.870 / 0.927 | 20 |
| rerank top 30, score less 0.5 log(fused rank) | 0.870 / 0.913 | 0.478 / 0.652 | 0.886 / 0.943 | 30 |
| rerank top 40, score less 0.5 log(fused rank) | 0.870 / 0.913 | 0.457 / 0.630 | 0.878 / 0.951 | 40 |
| rerank top 30 | 0.848 / 0.913 | 0.457 / 0.609 | 0.878 / 0.935 | 30 |

What it says. The rank prior (subtract half the log of a passage's fused position from its
reranker score, so the reranker needs a clear margin to overturn what both arms agreed on) is
the one rule at the same cost that is never worse than the v0.2.0 order on any of the three
sets at recall@1, 3, 5 or 10. The gain is small: one question on dev, one on dev2, two on dev3 at
recall@5, and five more first-place hits on dev3. Reading 30 passages with the same prior gains
more at recall@10 (the depth the model now reads) on every set, for half again the reranker's
time, so it is an option (`--rerank-k 30`), not the default. The prior was chosen on these
three sets, so the next held-out score is its real test.

## Round five: deep retrieval, the model widens the search and judges the pool

Date: 2026-11-09. Raw: `deep-dev.json`, `deep-dev2.json`, `deep-dev3.json`, `deep-multi.json`,
and the three `deep-dev2-*` variants. Command: `sourcelens eval-deep --gold <set> --via cli`.

The plain version. Round three showed the misses are vocabulary: the asker says "card slip", the
handbook says "receipt", and no local model bridges that reliably. Round four showed the second
loss is ordering: the right passage is in the pool of twenty but not in the top five. Deep
retrieval adds one model call for each problem and leaves everything else in place.

1. **Expand** (`claude-haiku-5-5`): the question becomes three short searches in the handbook's
   words plus a two or three sentence passage written the way the handbook would state the
   answer (a "hypothetical passage"; the dense arm matches it against real passages).
2. **Pool** (code, local): the question as asked and each of the four searches run through the
   same BM25 and dense arms, 20 each; reciprocal rank fusion merges all ten lists; the top 30
   are the pool.
3. **Judge** (`claude-sonnet-5-5`): the model reads the 30 pooled passages, each with its page
   and heading and cut to 1,500 characters, and returns the numbers of the passages that state
   what the question asks, best first. Its picks go to the top in its order; every other
   pooled passage follows in the fused order.

The model cannot add a passage the local search did not return, never sees a gold set, and
never decides what counts as correct: scoring is the same anchor match as every other run.

| recall@5 (coverage@5 for multi) | v0.3 default before this round | asked only | expanded pool | judged |
| --- | --- | --- | --- | --- |
| dev, page's words (46) | 0.826 | 0.804 | 0.717 | **0.957** |
| dev2, asker's words (46) | 0.500 | 0.348 | 0.652 | **0.935** |
| dev3, model-drafted (123) | 0.870 | 0.789 | 0.837 | **0.959** |
| multi, two passages (15) | 0.70 | 0.533 | 0.633 | **0.967** |

What moved it, all measured on dev2 only and then checked on the other three sets:

- The expansion lifts the pool, not the top. recall@20 on dev2 goes from 0.630 to 0.870, and
  only two questions are missing from the pool entirely (they were eleven). The fused order of
  the bigger pool is no better at the top (recall@5 0.652), which is why the judge exists.
- The judge does the ordering. With Haiku as judge reading 700 characters a passage, dev2
  recall@5 was 0.804 (0.783 and 0.804 for pools of 30 and 40). Reading 1,500 characters took it
  to 0.891: three of the misses had the answer past the cut. Sonnet as judge, same 1,500
  characters, took it to 0.935, and recall@1 from 0.652 to 0.739.
- The cross-encoder before the judge did not help measurably (0.804 with it, 0.783 to 0.804
  without, Haiku judge) and costs about five seconds a question, so it is off by default
  (`--cross-encode` restores it). It was not re-measured under the Sonnet judge.

What is still missed on dev2: two answers never reach the pool, both on the anti-harassment
page (the search finds the same advice on other pages, which the gold set does not count), and
one answer sits in the pool but the judge prefers a passage on the same topic. dev3 was drafted
by `claude-sonnet-5-5`, the same model that now judges, so its 0.959 may flatter the judge; dev2
(written by a person) is the set to trust, and it agrees.

Cost and time. Two model calls a question, through the `claude` command line on a subscription,
so no API credit is spent; on the Messages API it would be about 9,000 input tokens a question,
nearly all of it the judge reading the pool. Latency is about 12 seconds a question run one at a
time (five fresh questions: 9.5 to 13.5 s), against 4.8 s for the local reranker, nearly all of
it the two calls; four questions in parallel bring the amortized cost to about 3 s each. That
is acceptable for a support agent drafting a reply, not for search-as-you-type.

## Held-out split, scored once for v0.3.0

Raw: `deep-heldout-v0.3.0.json`. Version v0.3.0 is commit `95e55f5` (deep retrieval with the
defaults above), frozen before the split was run, and scored once.

| stage | recall@1 | recall@3 | recall@5 | recall@20 |
| --- | --- | --- | --- | --- |
| v0.2.0 reranked (for comparison) | | | 0.542 | 0.833 |
| asked only (fused, no reranker) | 0.292 | 0.458 | 0.583 | 0.833 |
| expanded pool | 0.458 | 0.667 | 0.708 | 0.958 |
| **judged (v0.3.0)** | **0.708** | **0.917** | **0.958** | 0.958 |

The right passage is in the top five for 23 of 24 held-out questions (0.958, from 0.542), and in
first place for 17. The one miss (`h-04`) is a search miss: its passage ranks 96th after
expansion and never reaches the pool, so no judge could place it. The held-out number sits at
the dev numbers (0.935 to 0.959) rather than below them, which is what a change chosen on dev
and not fitted to it should look like. Answers have not been re-run on top of this retrieval;
that is the next measurement.

## Answers on deep retrieval, and the held-out answer score for v0.3.1

Raw: `answers-*-deep-*.json`, `answers-heldout-v0.3.1-deep.json`, `access-*-deep.json`.

Retrieval is the means; the answer is what an asker sees. With deep retrieval feeding the top
ten passages to the strict answer prompt, the answer cites the gold passage for 39 of 46 dev2
questions with `claude-haiku-5-5` answering and 43 of 46 with `claude-sonnet-5-5` (dev 43 and
44 of 46, dev3 108 and 112 of 123, multi 15 of 15 both). Sonnet was chosen on those dev
numbers, the version frozen at `3539d7c` (v0.3.1), and the held-out split answered once: 21 of
24 (0.875), from 12 of 24 in v0.2.0. One miss is the retrieval miss (`h-04`), one cited a
related passage instead of the gold one, and one refused with the gold passage among the ten.

The permission check was re-run through deep retrieval, because it adds two places a forbidden
passage could slip in. Every search the model proposes runs through arms that rank only what the
asker may read, and the judge reads only the pool those arms return; the expansion call sees the
question, never a passage. Measured: zero chunks leaked to a denied asker at any stage and zero
of 36 gold passages surfaced, on dev and on dev2; authorized recall@5 0.978 and 0.935.

## Citations: does each cited passage state its claim (v0.3.2)

Raw: `citations-*.json`. The code-only citation precision counts only the gold anchor's passage,
so it is capped near 0.5 for an answer that cites two passages, however true both are. With
deep retrieval, Sonnet's answers cite about two passages each (2.5 on dev2). `eval-citations`
checks each (passage, sentence) pair with `claude-haiku-5-5`, a different model from the one
that answered, which sees only the sentence and the full passage.

| set | code-only precision | citations supported | answers with every citation supported |
| --- | --- | --- | --- |
| held-out, frozen v0.3.1 answers, checked once | 0.458 | **0.918** (56 of 61) | 20 of 24 |
| dev2 | 0.374 | 0.821 | 34 of 48 |
| dev | 0.449 | 0.824 | 34 of 47 |
| dev3 | 0.557 | 0.845 | 91 of 122 |
| multi | 0.649 | 0.88 | 13 of 15 |

Reading the dev2 rejects by hand: most are sentences carrying two facts with one citation that
states only one of them, or a citation to a passage that names the topic but not the rule.
Three fixes were measured on dev and rejected because each lost correct answers: a prompt that
cites less (dev2 correct 0.935 to 0.870), a one-fact-per-sentence prompt (0.935 to 0.848, dev3
0.911 to 0.878) and a second Sonnet call that prunes unsupported citations (0.935 to 0.913,
dev3 0.911 to 0.870, supported share only 0.82 to 0.86). The two checkers also disagree on
borderline pairs, so this measure has its own noise of a few points.

Traps: the held-out trap answered (`h-trap-02`) is one of the two flagged as answerable when
v0.2.0 was scored; on dev, the only trap answered is `trap-02`, the Brazil leave question the
handbook does answer. On traps the handbook really cannot answer, every one was refused on dev
and held-out; dev2's `trap-05` (a Japan meal allowance, answered with the global $120 daily
cap) is arguable. The pinned split is not edited.

## What the gold set is, and what it is not

Fifty-one questions written by one person in one sitting against pages he had just read. That
makes them realistic in form (they are the questions a new hire asks) and easy in one respect:
the author knew which page held the answer, and the questions use the page's own vocabulary more
often than a real asker would. Five traps have no answer in the fetched sections; retrieval is
not scored on them (there is nothing to find), and they become meaningful when answering is
built, where the right output is a refusal. One question is multi-passage and two depend on a
date. A held-out split written later, from questions other people ask, is the honest next step
and is pinned by hash once it exists.

## Decisions taken from this report

0. Vocabulary mismatch is the problem to work on. Measured in round three: the asker-language dev
   set confirms it (0.978 to 0.304), a larger embedder is the only retrieval-side lever that moves
   the ceiling, the heading-path arm and fusion weights do not, and the remaining misses need
   query rewriting, which is the first step that calls a model.
1. Fuse BM25 with dense; report `ts_rank_cd` but do not fuse it.
2. Keep all three chunkers indexed. The default moved from `fixed` with `bge-small` (v0.1.0) to
   `heading+` with `bge-base` in round three: it gives up 0.17 on the page's words to gain 0.17
   on the asker's, and its cited passages are cleaner to read.
3. Latency is the first thing to fix before any of this is served to a person. Nine reranker
   configurations later: nothing under a second beats fusion alone, truncating passages is a
   trap, and MiniLM-L-12 (0.913 at 2.3 s) is the only middle point. Round three added one
   measured route: nomic dense with no reranker holds the best asker-language recall at about a
   tenth of a second. Shorter chunks and a GPU remain unmeasured.
4. Permissions go into every arm before ranking, never onto the result list. Zero leaks at any
   stage on both dev sets is the property; `eval-access --strict` is the gate.
5. Multi-passage questions are scored by coverage, and splitting the question without a model
   fills the pool but not the top five. The multi-hop step is a model-side change (answer per
   part, or read more than five passages), measured against `gold/multi.jsonl`. Reading ten
   answered all 15.
6. The reranker's score gets a small prior from the fused rank (`--rank-prior 0.5`, the default
   since v0.3). Two dev sets could not tell eleven rules apart; a third, model-drafted set of
   123 questions could, and this was the only rule at the same cost never worse on any of the
   three. Its gain is
   small and the held-out split has not seen it.
7. Deep retrieval (v0.3.0) is the route that clears the bar: a model expands the question into
   the handbook's words before the local search and judges the pooled passages after it.
   recall@5 0.935 on the asker's words and 0.958 on held-out, at about 12 seconds and two model
   calls a question. The local path stays the fast route and the fallback.
