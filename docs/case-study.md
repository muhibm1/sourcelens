# Case study draft: SourceLens, retrieval evaluation over a document set (currently Marginalia)

A draft for the portfolio site, in the shape of the existing case studies (problem, decision,
result; card; at a glance; stats; sections). Numbers are from `docs/retrieval-report.md` at
commit 9f53e82, 2026-11-05. Nothing here mentions cost, tooling or how the work was produced; the
answer numbers are a placeholder until the model step has run.

## Deployment summary

- **Problem.** Every team wants a question-answering system over its own documents, and most
  ship one without knowing whether it finds the right passage. The usual demo is tuned on
  questions written by the person who just read the pages, which is exactly the person who will
  never ask them.
- **Decision.** Build the retrieval first and measure it before answering anything: a public
  company handbook as the corpus, three ways of cutting pages into passages, keyword and meaning
  search fused and reranked, and three question sets, one written in the handbook's words, one
  rewritten in a new hire's words, one held out and scored once per frozen version.
- **Result.** The right passage is in the top five for 45 of 46 questions written in the
  handbook's words, 14 of 46 when the same questions are asked the way a new hire types them,
  and 13 of 24 held-out questions. That gap is the finding, and the work since has been about
  closing it: a larger embedding model lifts the asker-language number to 25 of 46, the remaining
  misses are all vocabulary, and the next step rewrites the question before searching.

## Card

- Eyebrow: Open source · Retrieval · Evaluation
- Title: A handbook that answers in the asker's words
- Summary: Retrieval-augmented question answering over the GitLab Handbook with the measurement
  as the headline: three chunkers, hybrid search with reranking, and three hand-written question
  sets that show exactly where a well-tuned system fails when real people ask.
- Tags: "recall@5 0.98 in the page's words, 0.30 in the asker's", "every miss attributed to a stage"

## At a glance

- My role: designed and built it in November 2026 as a dedicated retrieval project, after
  building retrieval into two earlier systems without a measurement I could stand behind.
- What it is: an open-source retrieval and evaluation harness over a public company handbook,
  with a cited-answer step that refuses when the handbook does not hold the answer.
- Stack: Python, Postgres full-text search, BM25, ONNX embedding and reranking models on CPU,
  reciprocal rank fusion, exact vector search, hand-written gold sets pinned by hash.
- Where it stands: retrieval measured and written up; the answer step is built and its first run
  is next; the held-out split stays frozen until the next version.

## Stats

- 624 pages, 11 handbook sections, pinned to one commit
- 0.978 → 0.304: recall@5 on the same 46 questions, in the page's words and then the asker's
- 12 of 46 asker-language answers never retrieved by the best configuration, every one a
  vocabulary gap
- 204 of 624 pages edited in three months; 2 gold answers did not exist three months ago
- 0 passages leaked to a denied asker, across every retrieval stage, on 92 questions
- 9 of 15 two-passage questions get both passages into the top five; the two that span pages do not

## Sections

### The problem

A retrieval-augmented system looks finished the day its demo works. The demo's questions were
written by the builder, who had just read the pages, so they reuse the pages' words: "probation
period", "referral bonus", "co-working day pass". Keyword search and a small embedding model are
excellent at exactly that. A new hire asks "how long is the trial period at the start of the
job" and "do I get the referral money if I refer a summer intern", and the same system returns
the wrong page with the same confidence.

The second problem is that nobody can say where the loss happens. Was the passage never
retrieved, retrieved but fused too low, or retrieved and then reranked out? Without that
attribution every fix is a guess.

### What I built

- **A pinned public corpus.** Eleven people, finance and company-policy sections of the GitLab
  Handbook (624 pages) at one commit, so a question set stays meaningful against the text it was
  written for. A freshness command compares any newer commit and reports which pages, passages
  and gold answers moved.
- **Three chunkers, compared.** Fixed 250-word windows, heading-scoped sections, and
  heading-scoped sections with the heading path embedded. Long lists split at items and long
  tables at rows with the header carried as context, because a 4,600-character list chunk is
  silently truncated by the embedding model.
- **Hybrid retrieval with every stage kept.** Postgres full-text, BM25 over the same stemmed
  words, dense vectors searched exactly, reciprocal rank fusion, and a cross-encoder reranker
  over the top 20. Every hit carries its rank at every stage, so each miss is attributed.
- **Three question sets.** A development set in the handbook's words; the same questions
  rewritten the way a new hire types them, with the same answers, so vocabulary is measured on
  its own; and a held-out set written afterwards, pinned by hash, refused by the evaluation
  unless a version is named, and scored once per version. Each set has trap questions with no
  answer in the corpus, for the refusal step.
- **Permissions as an input to ranking.** Each handbook section has an audience; the asker's
  groups go into every search arm before anything is ranked, so a forbidden passage never takes
  a rank and an empty result never confirms a page exists. An evaluation asks every question as
  someone who may read the answer and as someone who may not: zero passages leaked across all
  stages on both question sets, and authorised recall is slightly higher than unfiltered.
- **A cited-answer step behind one interface.** The question is rewritten into the handbook's
  register, the top passages are shown numbered, and the answer cites them or says exactly "Not
  in the handbook." Every reply is recorded so a rerun replays it; a run prints what it will cost
  and stops until told to go. Answer quality is scored by code against the gold anchors, not by
  another model.

### What the measurement found

| configuration | in the page's words | in the asker's words | held-out |
| --- | --- | --- | --- |
| keyword search alone | 0.717 | 0.109 | 0.375 |
| meaning search alone (small model) | 0.522 | 0.196 | 0.292 |
| both fused, then reranked (first version) | 0.978 | 0.304 | 0.542 |
| larger embedding model, heading-scoped passages, fused | 0.804 | 0.478 | not yet scored |
| larger embedding model, meaning search only, reranked | 0.717 | 0.543 | not yet scored |
| second embedding model (longer window), meaning search only, no reranker | 0.783 | 0.543 | not yet scored |

Recall@5: the share of questions whose answering passage is among the top five returned.

- **Vocabulary alone costs two thirds of the recall.** Same passages, same index, same reranker;
  only the wording of the question changed.
- **The loss is upstream of the reranker.** Ten of 24 held-out answers never reached the
  reranker's pool. A reranker reorders what it is given; it cannot summon a passage from rank 30.
- **A keyword arm with nothing to find does harm.** In reciprocal rank fusion a passage only the
  meaning arm found scores once while noise the keyword arm also lists scores twice, so the
  right passage's rank roughly doubles and falls past the cutoff. Weighting the arms is no middle
  path; a third arm over headings makes it worse.
- **A larger embedding model is the one lever that moves the ceiling.** It lifts the share of
  asker-language answers reachable within 20 from 0.63 to 0.74. The twelve it still never sees
  are pure vocabulary: "the original paperwork" for receipt, "move abroad" for relocation. Those
  need the question rewritten before retrieval, which is what the answer step does.
- **A second embedder confirms the ceiling instead of raising it.** A model with a window long
  enough that no passage is truncated, once given the prefixes it was trained with, reaches the
  same reachable-within-20 share and misses the same twelve questions. Its own ranking is good
  enough that dropping the reranker keeps the asker-language recall and cuts the time per
  question from 4.8 seconds to about a tenth of a second.
- **A handbook moves.** A third of the pages changed in three months, and two gold answers did
  not exist then. An index built once is stale within weeks; the vector cache keyed by text makes
  the monthly re-index embed about 800 passages instead of 5,000.

### Where it stands

Retrieval is measured, written up with every run's raw output, and reproducible with one
command. The answer step is built; its first run, and the second scoring of the held-out split,
are the next milestone. Further work needed: latency on a CPU (the reranker is most of the 4.8
seconds per question), answering with the date a rule became true, and a second corpus to show
the harness is not tied to one dataset.
