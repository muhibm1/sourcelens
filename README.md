# SourceLens, retrieval evaluation over a document set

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
sent to any service. A clean checkout first builds the index, which takes about 45 minutes on a four-core
machine (see "Run it"); with the index built, the answer-quality replay from the recorded model replies takes
about 9 minutes.

## Headline: 200 real support tickets, an answer key nobody here wrote

To test it on a system it was not built for, SourceLens was pointed at the Wix Help Center
(6,221 articles) and scored once on [WixQA](https://huggingface.co/datasets/Wix/WixQA)'s
ExpertWritten set: 200 real customer tickets, each answered by Wix support experts, reviewed by
three peers, and labelled with the help articles the answer needs. The rules were written down
before any scoring, the code was frozen, and each system ran once.

| system | right articles in the top five (recall@5) | answer overlap with the expert (token F1) |
| --- | --- | --- |
| keyword search over whole articles | 0.19 | |
| dense search over whole articles (the benchmark paper's design, rebuilt) | 0.64 | 0.41 |
| plain Opus with a search tool, same articles | 0.87 | |
| **SourceLens** | **0.89** (0.93 on one-article tickets) | **0.50** |
| the benchmark paper's own baselines | not the same measure | 0.36 to 0.43 |

- SourceLens finds 25 points more of the experts' articles than whole-article search (95%
  interval +19 to +32), and its answers overlap the experts' more than any baseline in the paper.
- Code checks every quoted claim against the article it cites: 1,503 of 1,529 pass (98%).
- A strong model searching for itself does about as well on retrieval (0.87, within noise).
  SourceLens matches it with smaller models, a fixed two calls a ticket, and checkable quotes.
- The goal was 93% overall; it reached 89%. A second labeler agreed with only 65% of the
  experts' article choices on practice tickets, so no system can score near 100% on this key.

Full results, the comparison with the paper and what the numbers do not show:
[docs/wixqa-results.md](docs/wixqa-results.md). The rules fixed before scoring:
[docs/wixqa-protocol.md](docs/wixqa-protocol.md).

## Results on the GitLab Handbook

The first corpus. Here the questions and answer key were written for this project, so the
WixQA run above is the stronger evidence.

For 23 of 24 held-out questions, written afterwards and scored once, the passage
holding the answer is among the top five returned (recall@5 0.958, up from 0.542 in v0.2.0). On
the same questions rewritten in a new hire's own words, it is there for 43 of 46 (0.935, from
0.500). That is v0.3.0, "deep retrieval": a model rewrites the question into the handbook's
words before the local search, and reads the pooled passages after it to put the ones that
answer first. It costs two model calls and about 12 seconds a question. With answers written
on top of it, 21 of 24 held-out answers cite the right passage (0.875, from 12 of 24); see
[Answers](#answers). The local path alone,
with no model, stays available and is what the earlier rows measure.

| configuration | dev r@5 | asker-language dev r@5 | held-out r@5 | latency p50 |
| --- | --- | --- | --- | --- |
| `fixed` chunks, `bge-small`, BM25 alone | 0.717 | 0.109 | 0.375 | 5 ms |
| `fixed`, `bge-small`, dense alone, no rerank | 0.522 | 0.196 | 0.292 | 25 ms |
| `fixed`, `bge-small`, BM25 + dense fused, no rerank | 0.804 | 0.152 | 0.542 | about 60 ms |
| `fixed`, `bge-small`, fused, reranked (v0.1.0 default) | **0.978** | 0.304 | 0.542 | 5.7 s |
| `heading+`, `bge-base`, fused, reranked (v0.2.0 default) | 0.804 | 0.478 | 0.542 (v0.2.0) | 4.8 s |
| the same, reranker score less 0.5 log(fused rank) | 0.826 | 0.500 | not scored | 4.8 s |
| `heading+`, `bge-base`, dense only, reranked | 0.717 | 0.543 | not scored | 4.8 s |
| `heading+`, `nomic-embed-text-v1.5`, dense only, no reranker | 0.783 | 0.543 | not scored | 0.1 s |
| **deep retrieval: expand, pool, judge (v0.3.0, `eval-deep`)** | 0.957 | **0.935** | **0.958 (v0.3.0)** | about 12 s |

Deep retrieval also gets both passages of a two-passage question into the top five for 14 of 15
(coverage@5 0.967, from 0.70), and 0.959 on a third dev set of 123 questions. Measured
2026-11-09, GitLab Handbook at commit `74bb2fbd`; raw runs in [`docs/`](docs/), the reasoning in
[docs/retrieval-report.md](docs/retrieval-report.md) (round five and the v0.3.0 held-out
section).

How the earlier versions got here: on 46 development questions v0.1.0 found the answer in the
top five for 45 (0.978), but for only 14 (0.304) when the same questions were asked in a new
hire's words, and for 13 of 24 held-out questions (0.542). The system was strong when a question
used the page's vocabulary and weak when it did not, which is the case that matters. The
held-out column is scored once per frozen version.

What the measurement decided, each written up in the report:

- Deep retrieval (round five) fixes both losses the local path has. Rewriting the question into
  three handbook-style searches plus a hypothetical answer passage lifts the pool (asker-language
  recall@20 0.630 to 0.870); a model reading the pool of 30 does the ordering (recall@5 0.652 to
  0.935). Reading 1,500 characters of each passage instead of 700, and a stronger judge model,
  were each worth about four points; the local cross-encoder before the judge was not.

- The held-out loss is upstream: ten of the 24 answers never reach the reranker's pool, so no
  reranker can recover them. A second dev set that rewrites every dev question in asker's words
  (same answers) confirms the cause: vocabulary alone takes recall@5 from 0.978 to 0.304.
- A keyword arm with nothing to find does harm: fusing BM25 halves the rank of passages only the
  dense arm found, pushing them past the reranker. Weighting the arms is not a middle path, and
  a third arm over heading paths makes it worse. A larger embedder (`bge-base`) is the one lever
  that lifts the ceiling, 0.63 to 0.74 recall@20 on asker-language questions. A second embedder
  with a longer window (`nomic-embed-text-v1.5`, once given the prefixes it was trained with)
  reaches the same ceiling and misses the same twelve. Those answers need the query rewritten
  into the page's register, which is a model call.
- A third dev set (`gold/dev3.jsonl`, 123 model-drafted questions over 123 pages no other set
  uses, each answer quote checked verbatim and judged by a second model) is big enough to tell
  ranking rules apart. One rule held on all three sets: let the reranker overturn the fused
  order only by a clear margin. It gains one to two questions per set at no extra cost and is
  now the default. The set is easier than the asker-language one, so it measures ordering,
  not vocabulary.
- Questions that need two passages (`gold/multi.jsonl`, 15 of them in the asker's words) get
  both into the top five 9 times out of 15 (coverage@5 0.70); the two that span pages or
  sections sit at ranks 23 and 36, because one query carries both halves of the question.
  Splitting the question at "and" and retrieving each part (`eval --split`, no model) brings
  every multi-passage answer within the top 20 and those two to ranks 2 and 9, but does not lift
  coverage@5, because two parts share five slots. That is the baseline for the multi-hop step.
- Fixed 250-word windows beat heading-based chunks on dev after reranking (0.978 against 0.848),
  part real, part an artifact of overlap; on held-out the heading chunkers fuse better (0.583,
  0.792 at 20) and the reranker hurts them.
- Postgres's own `ts_rank_cd` found the right passage within twenty for only half the dev
  questions; BM25 over the same stemmed words found it for 94 percent. Fusing a weak arm with a
  strong one made results worse.
- Nine reranker configurations: nothing under a second beats fusion alone, truncating passages
  to save time is a trap (recall@5 fell to 0.609), and `ms-marco-MiniLM-L-12-v2` is the one
  middle point (0.913 dev in 2.3 s). Latency on a CPU stays open.
- A third of these pages were edited in three months (`sourcelens freshness`), and two gold
  answers did not exist three months ago. Every chunk carries its commit date; answering with
  it is not built.

Latency figures are from a four-core CPU container with no GPU.

## How it works

1. **Fetch.** `sourcelens fetch --commit <sha>` checks out the named handbook sections at one
   commit and writes `corpus/manifest.json` (commit, date, sections, file count, license).
2. **Chunk.** Every page is cut three ways, so the choice can be measured: `fixed` (250-word
   windows, 50 overlap), `heading` (one chunk per heading section, long ones split at
   paragraphs) and `heading+` (same cuts, but the heading path is embedded with the body).
   Front matter, Hugo shortcodes and comments are stripped first. Chunk ids are hashes of
   path, strategy and span, so the same corpus always gives the same ids.
3. **Store.** Chunks and their provenance go to Postgres with a generated full-text index.
   Dense vectors (`BAAI/bge-base-en-v1.5`, 768 dimensions; `bge-small` before round three) go to an exact-search matrix on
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

6. **Filter by who is asking.** A policy in `sourcelens/access.py` maps each handbook section to
   the groups that may read it (simulated: the handbook is public, so the policy is a plausible
   company, not GitLab's). `search --as finance,managers` and the answer step take the asker's
   groups, and every arm ranks only the chunks those groups may read, before any ranking
   happens, so a forbidden passage never takes a rank and an empty result never says the answer
   exists. `sourcelens eval-access` proves it on the gold set: for every question it asks as the
   groups that may read the answer and as the groups that may not, and counts any chunk a denied
   asker saw at any stage.

   | gold set | recall@5, no filter | recall@5, authorized asker | chunks leaked to denied askers | gold passages surfaced when denied |
   | --- | --- | --- | --- | --- |
   | dev | 0.804 | 0.826 | 0 | 0 of 36 |
   | dev2 (asker's words) | 0.478 | 0.543 | 0 | 0 of 36 |

   Authorized recall is a little higher than unfiltered because the filter removes competing
   passages from sections the asker cannot read. The policy is a table, so a real deployment
   swaps in its own (`--policy policy.json`).

7. **Deep retrieval (v0.3.0).** `eval-deep` wraps steps 4 and 5 with two model calls. Before
   the search, a small model (`claude-haiku-5-5`) writes three short searches in the handbook's
   words and one passage phrased the way the handbook would state the answer; each runs through
   the same BM25 and dense arms, and reciprocal rank fusion merges all of them into a pool of
   30. After the search, a stronger model (`claude-sonnet-5-5`) reads the pool and lists the
   passages that state what was asked, best first; those go to the top and the rest keep their
   fused order. The model can reorder the pool but never add to it, and code still decides
   what counts as a hit. Both calls go through the `claude` command line (`--via cli`) and are
   recorded in `replay/`, so a rerun replays them for free.

Full reasoning in [docs/design.md](docs/design.md).

## Run it

```bash
python3.12 -m venv .venv && . .venv/bin/activate     # Python 3.12 or newer: the pinned numpy 2.5 does not install on 3.11
pip install -e ".[dev]"
createdb sourcelens                              # any Postgres 14+; SOURCELENS_DATABASE_URL overrides
sourcelens fetch --commit 74bb2fbdef354f57211295638ac65cfae7c767f8
sourcelens index --strategy heading+             # also: heading, fixed; --embed-model picks another fastembed model
sourcelens eval --gold gold/dev2.jsonl --arms dense   # asker-language set; arms: bm25, dense[:weight], headings
sourcelens check-gold --gold gold/dev.jsonl      # every quote still present at this commit
sourcelens eval --gold gold/dev.jsonl            # per-stage table and reports/<gold>-<time>.json
sourcelens search "how much notice do I give before taking time off?"
sourcelens eval-deep --gold gold/dev2.jsonl --via cli --replay-only   # deep retrieval from the recorded replies
```

Tests: `pytest -q` (the Postgres store tests run only when `SOURCELENS_TEST_DATABASE_URL` is set; the
permission search tests connect as `postgres` on 127.0.0.1, or to `SOURCELENS_TEST_ADMIN_URL`, and
build `ps_test`, or the database named in `SOURCELENS_TEST_PERMSEARCH_DB`).
Lint: `ruff check . && ruff format --check .`.

Every pull request runs the shared pipeline in `.pipeline/`: leaked secrets, package holes, code
mistakes and workflow safety, then the lint, the tests with Postgres and the gold set check.
`./scripts/ci-local.sh` runs the same on your machine. There the database tests get throwaway databases
on the local Postgres, dropped at the end even when a run fails or is stopped, along with the ps_owner,
ps_search and ps_reader roles (those tests run only when the roles do not exist yet). It says what it
skipped when there is no Postgres. The pre-push hook runs it for you once you turn it on with
`git config core.hooksPath .pipeline/hooks`. GitHub also runs every check once a week, on Monday.

`requirements.txt` pins every package with its hash. After a change in `pyproject.toml`, write it again:
`uv pip compile pyproject.toml --extra dev --universal --generate-hashes --exclude-newer "7 days" -o requirements.txt`
(a hijacked release is usually caught within days).

Indexing embeds every chunk once. Measured on a clean four-core machine (2026-11-08), `bge-small`
embedded about 3 chunks a second: 8,154 chunks from 624 files took 45 min 43 s. `bge-base` is slower
still. Vectors are cached by text, so re-chunking re-embeds only what changed.

`eval`, `eval-answers` and the other evaluation commands write `reports/*.json` into the
checkout. Delete the new files (or `git clean -n reports` to preview) when you are done.

Exit codes: `eval` exits 0 when it ran, whatever the numbers; 1 when it could not run (no
corpus, unsound gold set, unreachable database); 2 for a usage error.

## Quote-verified answers (default since 2026-11-13)

Each claim in an answer now comes with the exact words it relies on and the passage they come from.
Code checks that the words are in that passage; a claim that fails is dropped, and an answer with
no claim left is a refusal. A number that appears nowhere in the passage or the question is flagged.

On 100 fresh questions written blind (never tuned on), Sonnet answering over deep retrieval, with
Haiku as the citation judge:

| | strict prompt | quote-verified |
| --- | --- | --- |
| answered with a correct citation | 0.965 | 0.953 |
| trap questions refused | 14 of 15 | 13 of 15 |
| citations judged supporting their claim | 0.831 | 0.958 |
| answers with every citation supported | 65 of 85 | 80 of 86 |

The cost is about one point of correct citations and one trap. The gain is 13 points of judged
citation support. Dev-set numbers are in `docs/quoted-answers.md`. The held-out set was not scored
for this version. The v0.3.1 numbers above were measured with the strict prompt; pass
`--answer-prompt strict` to reproduce them.

## Answers

**Current (v0.3.1): answers on deep retrieval.** `eval-answers --deep` answers from the top ten
passages deep retrieval returns. With `claude-sonnet-5-5` answering under the strict prompt, the
answer cites the gold passage for 21 of 24 held-out questions (0.875, from 12 of 24 in v0.2.0),
scored once after freezing at `3539d7c`.

| gold set | answered citing the gold passage, Haiku answering | the same, Sonnet answering (v0.3.1) |
| --- | --- | --- |
| held-out (scored once) | not run | **21 of 24 (0.875)** |
| dev2 (asker's words) | 39 of 46 (0.848) | **43 of 46 (0.935)** |
| dev (page's words) | 43 of 46 (0.935) | **44 of 46 (0.957)** |
| dev3 (123 drafted) | 108 of 123 (0.878) | **112 of 123 (0.911)** |
| multi (two passages) | 15 of 15 | 15 of 15 |

Are the citations right? The code-only score counts a citation as correct only when it is the
one gold passage, so an answer citing the gold passage and a second true one scores 0.5 there
(0.458 on held-out). `eval-citations` asks a different model (`claude-haiku-5-5`; Sonnet
writes the answers) whether each cited passage states the sentence it is attached to. On the
held-out answers, 56 of 61 citations do (0.918) and 20 of 24 answers have every citation
supported; on dev2, dev and dev3, 0.82, 0.82 and 0.85 of citations. That check is the one
number here a model gives, so it is reported beside the code-only score, never instead of it.
Three ways to make the model cite more carefully (cite less, one fact per sentence, a second
model pruning weak citations) each cost correct answers on dev and were not adopted.

The three held-out misses: one passage deep retrieval never found (`h-04`), one answer that
cited a related passage instead of the gold one, and one refusal with the gold passage shown.
Three of four held-out traps were refused; the fourth is one of the two v0.2.0 flagged as
answerable. The permission check also holds under deep retrieval (`eval-access --deep`): zero
chunks leaked to a denied asker at any stage, including the pool the judge reads, and zero of
36 gold passages surfaced, on both dev and dev2. Raw: `docs/answers-*-deep-*.json`,
`docs/answers-heldout-v0.3.1-deep.json`, `docs/access-*-deep.json`.

The rest of this section is the earlier, local-retrieval answer work.

The model step has run once per set on `claude-haiku-5-5`, through the `claude` command line
(`--via cli`), over the current default retrieval with the top five passages shown. Every reply
is recorded in `replay/claude-haiku-5-5-cli.jsonl`. Scoring is code against the gold anchors, not another model.

`eval-answers --replay-only` re-scores from those recorded replies without calling a model, but it
reproduces only the configurations whose exact prompts were recorded. On a clean run
(2026-11-08) that was `--gold gold/dev2.jsonl --combine`, with `--answer-prompt strict` (the default
before 2026-11-13), at the default `--k 10`. Every other configuration tried (dev2 without
`--combine`, dev, multi, and dev2 at `--k 5`) stopped at once with
`no recorded reply for this prompt`. Pass the file explicitly:

```bash
sourcelens eval-answers --gold gold/dev2.jsonl --combine --via cli \
  --replay replay/claude-haiku-5-5-cli.jsonl --replay-only
```

That run prints the top ten passages, so it reports recall@10 (0.696 combined, 31 of 46 answered
citing the gold passage). The first table below quotes recall@5 and was produced with five
passages shown, so its rows are not what the replay prints. Its match is the "dev2, with the fused-rank prior (current default)" row of the second table (ten passages). It takes about 9 minutes.

| gold set | rewrite first | recall@5 as asked | recall@5 rewritten | answered citing the gold passage | refused, gold not shown | answered from other passages, gold not shown |
| --- | --- | --- | --- | --- | --- | --- |
| dev2 (asker's words) | no | 0.478 | | 22 of 46 | 3 | 21 |
| dev2 (asker's words) | yes | 0.478 | **0.587** | **27 of 46** | 4 | 15 |
| dev (page's words) | yes | **0.804** | 0.739 | 34 of 46 | 5 | 7 |
| multi (two passages) | yes | 0.800 | **0.867** | 13 of 15 | 0 | 2 |
| dev2 (asker's words) | combined | 0.478 | **0.630** | **28 of 46** | 4 | 13 |
| dev (page's words) | combined | 0.804 | **0.891** | **40 of 46** | 0 | 5 |
| multi (two passages) | combined | 0.800 | 0.800 | 12 of 15 | 0 | 3 |
| dev2 (asker's words) | combined, strict prompt | 0.478 | 0.630 | **29 of 46** | **10** | **7** |
| dev (page's words) | combined, strict prompt | 0.804 | 0.891 | **41 of 46** | 0 | 5 |

Showing the model ten passages instead of five (now the default, `--k 10`), with the combined
search and the strict prompt; the recall columns are then recall@10:

| gold set | recall@10 as asked | recall@10 combined | answered citing the gold passage | refused, gold not shown | answered from other passages, gold not shown |
| --- | --- | --- | --- | --- | --- |
| dev2 (asker's words) | 0.587 | 0.717 | **32 of 46** | 5 | 8 |
| dev (page's words) | 0.870 | 0.935 | **43 of 46** | 0 | 3 |
| multi (two passages) | 0.867 | 1.000 | **15 of 15** | 0 | 0 |
| dev2, with the fused-rank prior (current default) | 0.609 | 0.696 | 31 of 46 | 5 | 9 |
| dev3 (123 drafted questions), current default | 0.927 | 0.935 | **103 of 123** | 5 | 3 |

With the rank prior, dev2 moved from 32 to 31 of 46, a one-question difference too small to
call: the prior's retrieval gain does not show up in answers at ten passages. On dev3, 5 of the 20 misses were refusals with the gold passage shown and 8 had no
gold passage to cite; the rest cited a different passage. Raw: `docs/answers-*-prior.json`.

Because the model uses what it is shown and the strict prompt keeps it from leaning on
neighbours, a longer list is close to free accuracy: three more correct answers on the asker's
words, two on the page's, and every two-passage question answered. The cost is about a fifth
more input per question; one question on the asker's words was refused with its passage shown.

"Combined" (`--combine`) keeps the passages found with the asker's own words and interleaves
those found with the rewrite, rank by rank, so the rewrite can add a passage but not push one
out. It is the best setting on both single-answer sets, and the recommended one: on the page's
words it turns the rewrite's loss (0.804 to 0.739) into a gain (0.891), with no false refusals.
On the two-passage set it gives back one question to rewrite-only, because interleaving two
lists leaves fewer slots for the second passage.

What it shows:

- **The model almost never wastes a passage it is given.** In the first four runs, all 96 times
  the gold passage was among the five shown, the answer cited it. In the combined runs it cited
  a different passage stating the same rule twice (`pto-01`, `leg-01`), which the anchor scorer
  counts as a miss. Every other miss is a retrieval miss, so answer quality on this corpus is
  retrieval quality.
- **Rewriting the question helps exactly where vocabulary is the problem.** On the asker's words
  it lifts retrieval from 0.478 to 0.587 and turns five wrong-passage answers into correct ones.
  On the page's words it hurts (0.804 to 0.739), because the question was already in the
  handbook's register. Adding the rewrite to the original query instead of replacing it fixes
  that: 0.630 and 0.891.
- **When the right passage is missing, the model usually answers anyway, unless told what not
  to accept.** On the asker's words it refused in 4 of the 19 misses and answered from
  neighbouring passages in 15. Those answers cite real text, but not the text that answers the
  question, which is the failure a user would not notice. A stricter answer prompt (`--answer-prompt strict`) says a passage on a related topic, or a rule for a
  different situation, is not enough. With it, wrong-passage answers fall from 13 to 7 on the
  asker's words, refusals rise from 4 to 10, every one of them on a question whose passage was
  not shown, and correct answers do not fall (28 to 29, and 40 to 41 on the page's words).
- **Traps.** On the page's words, every real trap got the exact refusal line. `trap-02` turns
  out not to be a trap: the handbook does state Brazil's parental leave terms, and the model
  answered them correctly with citations. It stays in the files, so earlier numbers stay
  comparable, and is reported here as a gold-set error. On the asker's words, `trap-01` got an
  honest "the handbook doesn't say" with a related citation instead of the exact line, which the
  strict scorer counts as not refused.
- **Citation precision is a lower bound.** Answers cite 1.7 passages on average; a cited passage
  counts as correct only when it quotes the gold anchor, so a supporting passage that does not
  quote it counts against precision (0.33 on the asker's words, 0.45 on the page's).

## What is not here yet

The next version is chosen on the dev sets, not on the held-out result. Answers on top of deep
retrieval (measured so far only on the local path), its latency (about 12 seconds a question,
nearly all of it the two model calls), a `search --deep` command, and a second corpus follow,
listed in [docs/design.md](docs/design.md).
