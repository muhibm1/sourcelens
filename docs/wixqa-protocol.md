# WixQA protocol, written before any scoring (2026-11-22)

## Why this test exists

Every question and answer key in `gold/` was written for this project. That leaves one question a
reader can fairly ask: who decided the right answer? This test answers it with a benchmark nobody
connected to SourceLens wrote.

[WixQA](https://huggingface.co/datasets/Wix/WixQA) (Wix AI Research, arXiv 2505.08643, MIT) is a
public benchmark for answering customer-support questions from a help center. It ships:

- a snapshot of the Wix Help Center: 6,221 articles, taken 2024-12-02;
- **ExpertWritten**: 200 real support tickets. Wix support experts wrote each answer, three peers
  reviewed it, and each question lists the articles its answer needs;
- **Simulated**: 200 questions distilled from real support chats and reviewed by experts;
- **Synthetic**: 6,221 questions a model wrote, one per article.

The data is pinned at dataset revision `d662dc42` and by the sha256 of each file
(`sourcelens/wixqa.py`).

## The rules, fixed now

1. **Practice sets and the test set are separate.** Simulated and Synthetic are for development:
   chunking, prompts and settings may be changed by looking at them. ExpertWritten is the test. No
   setting is chosen by looking at it.
2. **Frozen code, scored once.** The code is committed before ExpertWritten is run. The commit is
   recorded in the report (`--frozen <commit>`). One run per system. Whatever comes out is
   reported.
3. **The answer key is the benchmark's.** A retrieval hit means an article the benchmark lists in
   `article_ids`. Nothing here decides what counts as correct.
4. **Disclosure.** While inspecting the file format, the first two ExpertWritten rows (question,
   answer and article id) were printed. No other row was read before the scored run.

## What is measured

Code only, against the benchmark's `article_ids`:

- **recall@5** (primary): the share of a question's needed articles among the first five distinct
  articles returned, averaged over the 200 questions.
- **all@5**: the share of questions with every needed article in the first five.
- **cited a needed article**: the share of answers that cite at least one needed article.
- **claims that pass the quote check**: each claim carries an exact quote, and code checks the
  quote is in the cited passage.

Code only, against the expert's answer: **token F1**, the overlap measure the paper reports.

One number a model gives, reported apart: **factuality**, the share of the expert answer's facts
that the generated answer states. A third model (not the one that searches or answers) counts
them from the question and the two answers.

## What it is compared with

The paper's baselines search whole articles with the question as asked and show the top five to
a model. Two of them are rebuilt here on the same data, with the same answer model SourceLens
uses, so a gap comes from the design and not from a newer model:

- **keyword baseline**: BM25 over whole articles, top five;
- **dense baseline**: one embedding per article, top five. The paper used `e5-large-v2`; this
  rebuild uses `bge-base-en-v1.5`, the embedder SourceLens already runs, and says so wherever the
  number appears.

The paper's own figures are quoted beside them for reference: on ExpertWritten its "context
recall" is 0.73 with BM25 and 0.81 with E5, and token F1 is 0.36 to 0.43. Its context recall and
factuality were scored by GPT-4o, which is not rerun here, so those two are not like-for-like
with the numbers above. Token F1 is, and the rebuilt baselines should land in the paper's range
if the rebuild is faithful.

## How the model calls run

Deep retrieval makes two model calls per question (one widens the search, one orders the pool),
the answer is a third, and the factuality count a fourth. In this run the prompts are queued as
files and answered in batches by the named models, then recorded in `replay/wixqa/` so a rerun
replays them. Each prompt is answered on its own; the answering model never sees an answer key.

## Amendments before the test run (2026-11-23)

Made after the first practice results, before ExpertWritten is run, and recorded here so the
change is visible.

1. **Practice data split.** Simulated is split by the sha256 of each question: the first 100 by
   hash are the development half, used to look at misses and change things. The other 100 are a
   practice hold-out, scored once just before freezing, to check the changes did not just fit the
   25 misses. Synthetic is used only as a regression guard; whole-article search already reaches
   0.96 there, so it cannot tell designs apart.
2. **Secondary numbers, fixed now.** Beside recall@5 (still primary): recall@10, any@5 (at least
   one needed article in the top five), all@5, the split between single-article and
   multi-article questions, and a 95% bootstrap interval on the gap to the dense baseline over
   the same questions.
3. **Systems scored on ExpertWritten, and nothing else there:** the keyword baseline, the dense
   baseline, local passage search with no model, and the final SourceLens configuration. No
   variant or ablation is run on it.
4. **How good is the answer key itself?** Some practice misses return an article that answers as
   well as the listed one, or have an expert answer that does not fit the question. To estimate
   that ceiling, a blind second labeler (a model that is not part of the pipeline) is shown, on
   practice questions only, the question, the expert answer and a shuffled mix of listed and
   returned articles, and marks which ones a support agent would need. Agreement with the key is
   reported as a secondary figure. It never changes the key or the primary score.
5. **Disclosed limits of the baselines.** The dense baseline embeds each article once, and the
   embedder reads only its first 512 tokens.

## Practice results that set the final configuration (2026-11-23)

All on Simulated; recall@5 of the needed articles.

| system | development half (100) | practice hold-out (100, scored once) |
| --- | --- | --- |
| keyword baseline (BM25, whole articles) | 0.193 | 0.228 |
| dense baseline (one vector per article) | 0.555 | 0.688 |
| local passage search, no model | 0.450 | 0.618 |
| first deep retrieval (model ranks 30 passages) | 0.778 | not scored |
| **article-level deep retrieval (final)** | **0.838** | **0.873** |

- The same article choice made by a stronger model (Opus instead of Sonnet) scored 0.812 on the
  development half, so the choice stays with Sonnet.
- The blind second labeler (Opus, outside the pipeline) on the development half marked 65% of
  the key's articles as needed; of the 20 questions where SourceLens missed a key article, it
  judged 10 answerable from the returned articles alone.
- Answers on 50 development questions: showing the answerer only two passages per article
  produced 10 refusals with the right article in hand. The final answerer sees each of the top
  five articles in page order (up to 6,000 characters each) and refuses only when nothing bears
  on the question: 1 refusal, 346 of 352 claims pass the quote check, token F1 0.358 against the
  dense baseline's 0.218.

## Final configuration, frozen before the test run

`eval-wixqa --system deep-articles`: Haiku writes the searches, Sonnet chooses the articles,
Sonnet answers with quoted claims; Opus counts stated facts for the factuality secondary. The
commit is recorded in each ExpertWritten report as `frozen`.
