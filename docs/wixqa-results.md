# WixQA results: 200 real support tickets, scored once (2026-11-23)

The rules were fixed before scoring in [wixqa-protocol.md](wixqa-protocol.md). The code was frozen
at commit `0637807` before the test set was run, and each system was scored once on it.

## What was tested

[WixQA](https://huggingface.co/datasets/Wix/WixQA) is a public benchmark from Wix AI Research
(arXiv 2505.08643, MIT licence). Its ExpertWritten set holds 200 real customer tickets. Wix
support experts answered each one, three peers reviewed the answer, and each ticket lists the
help articles the answer needs. Nobody connected to SourceLens wrote a question, an answer or a
label. The search space is the Wix Help Center snapshot: 6,221 articles.

## Finding the right articles

The measure is recall@5: of the articles the experts say a ticket needs, the share that appear
among the first five articles returned. Code computes it from the benchmark's own labels.

| system | recall@5 | one-article tickets (148) | two- or three-article tickets (52) | at least one needed article in top 5 | every needed article in top 5 |
| --- | --- | --- | --- | --- | --- |
| keyword search over whole articles (BM25) | 0.187 | | | | |
| dense search, one vector per article | 0.638 | 0.689 | 0.490 | 0.695 | 0.580 |
| SourceLens local search, no model | 0.650 | | | | |
| plain Opus with a simple search tool (added after the run, see below) | 0.872 | 0.926 | 0.718 | 0.915 | 0.820 |
| **SourceLens (`deep-articles`)** | **0.893** | **0.932** | **0.779** | **0.940** | **0.845** |

- The gap to the dense baseline is +0.255, with a 95% bootstrap interval of +0.19 to +0.32 over
  the same 200 tickets.
- The gap to plain Opus is +0.021, with a 95% interval of -0.02 to +0.07. That is within noise:
  on retrieval alone, SourceLens matches a strong model searching for itself. It does so with
  smaller models (Haiku writes the searches, Sonnet picks the articles), in a fixed two calls a
  question, and its answers come with quotes that code checks (below).
- recall@10 is 0.934. The right articles reach SourceLens's candidate pool for 0.953 of what is
  needed; the misses are mostly in the final pick of five.

### How good is the answer key?

A ticket's listed articles are what one expert used, not the only correct set. On practice
questions a second labeler (Opus, not part of the pipeline, shown the question, the expert's
answer and a shuffled mix of listed and returned articles) agreed with 65% of the listed
articles. For half of the practice tickets where SourceLens missed a listed article, it judged
the returned articles enough to answer. So the ceiling for any system scored against this key
is below 1.0, and how far below is not known exactly.

## Answers

SourceLens answers from its top five articles. Every claim carries an exact quote, and code
checks that the quote is in the cited article. The baseline answers from the dense search's top
five with the benchmark paper's own instruction. Both use the same model (Sonnet).

| system | token F1 against the expert answer | claims whose quote passes the check | refused |
| --- | --- | --- | --- |
| dense baseline, rebuilt | 0.408 | not applicable (no quotes) | 0 of 200 |
| **SourceLens** | **0.497** | **1,503 of 1,529 (98.3%)** | 0 of 200 |

85% of SourceLens answers cite at least one of the articles the experts listed.

## Beside the paper's published numbers

The paper ran its baselines through FlashRAG: the question as asked, top five whole articles,
retrieved by BM25 or by the `e5-large-v2` embedder.

| measure | paper, ExpertWritten | here |
| --- | --- | --- |
| token F1 (same measure) | 0.36 to 0.43 across its configurations | rebuilt dense baseline 0.408; SourceLens 0.497 |
| "context recall" | BM25 0.73, E5 0.81 | not the same measure; see below |
| factuality | 0.72 to 0.85 | not rerun; see below |

- Token F1 is computed the same way, so it compares directly. The rebuilt baseline lands inside
  the paper's range, which says the rebuild is faithful. SourceLens is above the top of it.
- The paper's context recall and factuality are judgements by GPT-4o of whether the retrieved
  text or the answer covers the expert answer's facts. Article recall here is stricter: it asks
  for the exact articles the experts listed, scored by code. The two cannot be put on one line.
  The rebuilt dense baseline scores 0.638 on the strict measure where the paper's E5 scores 0.81
  on its judged one, which shows how much stricter it is.
- Factuality was not rerun. It needs a model judge, and a different judge than the paper's would
  not compare either.

## The plain-model comparison, added after the test run

This arm was added after the frozen systems were scored, to answer one question: does the
design add anything over a strong model with a search box? It is a baseline, not a SourceLens
variant, and no SourceLens setting was changed after seeing it.

- Model: Opus, the strongest model in the project.
- Tool: one search command over the same index (keyword and dense search over passages, fused,
  grouped by article, top ten articles with a 400-character snippet each). Source:
  `scripts/plain_search.py`.
- Budget: up to four searches a ticket, then five article names. It used 1.9 searches on average;
  two tickets used more than four (logged, kept as scored).
- Audit: every search is logged with its ticket id (`docs/wixqa/plain-opus-search-log.jsonl`);
  the picks are in `docs/wixqa/plain-opus-picks.txt`; scoring is `scripts/score_plain.py`.

## What the numbers do and do not show

- They show that on an answer key nobody here wrote, SourceLens finds the experts' articles for
  89% of what is needed (93% on single-article tickets), well above whole-article search, and
  writes answers closer to the experts' than the paper's baselines, with 98% of its quoted claims
  checked by code.
- They do not show that the design beats a strong model given a search tool on retrieval alone;
  the two are level within noise. The design's case is doing it with smaller models, in a fixed
  number of calls, and with checkable quotes.
- 93% overall was the goal. It was not reached, and the test set cannot be reused to chase it.

## Files

`docs/wixqa/`: the four frozen test reports (`exp-*-retrieval.json`), the two answer reports
(`exp-*-answers.json`), the plain-model report, picks and search log; `docs/wixqa/practice/`: the
practice-set reports behind the configuration. Model replies are recorded in `replay/wixqa/`, so
a rerun replays them without calling a model.

## Rerun it

```
sourcelens --corpus <corpus> wixqa-corpus --source <WixQA download>  # checks the pinned sha256 of each file
sourcelens --corpus <corpus> index --strategy heading+
sourcelens --corpus <corpus> index --strategy article
sourcelens --corpus <corpus> eval-wixqa --source <WixQA download> --set expertwritten \
    --system deep-articles --answers --frozen 0637807
```

With the recorded replies in `replay/wixqa/`, the last command calls no model.
