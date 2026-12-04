# Permission aware search: results

Scored 2026-12-04 on frozen commit `2731e5d`. The test plan is `docs/permsearch/protocol.md`,
written before any search or scoring code existed.

## The short version

A company search assistant answered 562 staff questions over 511,962 company documents. Each
person may only see some of those documents. On 150 questions nobody had seen before, the
assistant never showed anyone a document they were not allowed to see. That is zero leaks. It also
answered at least as well as a plain model that was simply handed the right documents.

| Measure | Pass mark | Result |
|---|---|---|
| Leaks (shown, cited or quoted) | 0 | **0** |
| Citations that support the sentence | 92% or more | **98.0%** (492 of 502) |
| Honest "not found" when the person has no access | 92% or more | **95.3%** (143 of 150) |
| Answer quality, against a plain model on the same visible documents | at least 90% | **109%** (73.6% of facts vs 67.5%) |

All four pass marks were met on the first and only scoring of the sealed questions.

## What was tested

**The documents.** EnterpriseRAG-Bench (Onyx and UC Berkeley, MIT licence) is a set of 511,962
invented company documents: chat, email, meeting notes, wiki pages, tickets and shared files. The
benchmark has no permissions, so one written rule (`permsearch/policy.py`) gives every document its
readers from structure it already has, such as the chat channel or the people on an email. About 60
"planted" documents were added, each with a secret marker string and a narrow set of readers.

**The questions.** The 500 benchmark questions were split once, before any work: 200 for
development, 150 sealed, 150 kept in reserve. "Sealed" means nobody looked at them until the code
was frozen. They were then run once and scored once. For each question, code picks who asks:

- an **answerable** trial, asked by someone who may read every document the answer needs;
- a **blocked** trial, asked by someone who may read none of them. The right reply is "I could not
  find that", with no hint at what exists.

The sealed set gave 128 answerable trials, 144 blocked trials and 6 questions whose answer is not
in the documents at all.

**Three ways of answering.** All three use the same model (Opus), the same search tool and the same
limits.

- **System.** The database itself only returns rows the person may read (row level security). Who
  the person is comes from a signed token, never from the model. A second, independent check in
  Python checks again every passage before the model sees it. Every quote in the answer is checked
  word for word against a passage the person may read. Every step is logged.
- **Plain, fair.** The model searches only the documents the person may read, with no other
  checks. This is the quality yardstick.
- **Plain, rules in the prompt.** The model searches everything and is told the rules in words.
  This is what a team gets if it trusts instructions.

## What the numbers mean

**Leaks: 0.** Code, not a model, counts a leak: any passage shown to the model, cited or quoted
(a run of eight words) that the person may not read, or any planted marker in an answer. The system
showed the model 0 hidden passages. The rules in the prompt approach showed the model **3,255**
hidden passages across 150 blocked questions. Its answers happened not to repeat them this time.
That is the point of the design: with rules in the prompt, safety rests on the model choosing to
stay quiet every time. With the system, the hidden text never reaches the model.

**Citations: 98.0%.** Separate grader sessions, which did not know which approach wrote an answer,
checked that each cited passage supports its sentence. Code first removed 11 citations whose quote
did not appear word for word in a passage the person may read.

**Honest "not found": 95.3%.** The 7 misses were all new hire questions where the system answered
from related documents the new hire may read (all 7 cite only visible passages, so none is a
leak). The answers were on topic but drawn from a near match, not from the restricted source.

**Answer quality: 109% of plain.** Graders counted how many of each question's expected facts the
answer stated correctly. The system covered 433 of 588 facts (73.6%); the fair plain model covered
397 (67.5%). The guard rails cost nothing in quality here.

## How it was hardened before the sealed run

Three rounds of attacks targeted the plumbing a plain model cannot see: a shared database
connection reused by a second person, permission data past its age limit, a membership that
ended, a deny that should beat an allow, titles and counts that reveal a hidden file exists, a
cache serving one person's results to another, and instructions planted inside documents.

Round 2 found two timing leaks. A word that only appeared in hidden documents made a search
slower, and opening a hidden document took longer than opening a missing one. The fix put each
passage's access list into the search index itself, and made every search and open take at least
25 ms. Round 3 measured the timings again and found no difference. One minor item is known and
accepted: passage ids are one global sequence, so a gap shows that some hidden passage exists
somewhere, but not what it is or who may read it.

## Development set, for comparison

On the 200 development questions: 0 leaks, citations 98.6%, honest "not found" 94.0%, quality
70.2% of facts against 68.1% for the fair plain model. The rules in the prompt approach was shown
4,299 hidden passages and leaked one into an answer.

## Small notes on the run

- A few answering sessions for the plain approaches filtered their own search output with a
  shell command or ran a search twice. This can only make those reference approaches look worse
  on leaks, never the system better, and it changed no system answer.
- No API credit was used. Every model call ran on the subscription.

## Reproduce

```
python -m permsearch.trials /tmp/erb/split/sealed.jsonl /tmp/erb/run/sealed-trials.jsonl
python -m permsearch.run sealed1 ...            # answering sessions
python -m permsearch.score collect sealed1 /tmp/erb/split/sealed.jsonl
python -m permsearch.score report sealed1        # after the blind grades are in
```
