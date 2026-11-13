# Quote-verified answers (2026-11-13), dev sets only

The model returns each claim with the exact words it relies on and the passage they come from
(`--answer-prompt quoted`). Code checks that the quote is in that passage word for word (markdown,
case and spacing ignored). A claim that fails is dropped; an answer with no claim left is a refusal.
A number in a claim that appears nowhere in the passage or the question is flagged, not dropped.
Sonnet answering over deep retrieval, through the `claude` command, held-out not scored.

| set | claims passing the code check | cites the gold passage, strict prompt | cites the gold passage, quoted | citations judged supported, strict | citations judged supported, quoted | answers with every citation supported, strict | quoted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev2 (46) | 102 of 107 | 43 (0.935) | 39 (0.848) | 0.82 | 0.925 | 0.71 | 40 of 48 |
| dev (46) | 82 of 84 | 44 (0.957) | 42 (0.913) | 0.82 | 0.976 | not recorded | 45 of 47 |
| dev3 (123) | 205 of 212 | 112 (0.911) | 108 (0.878) | 0.85 | 0.962 | 0.75 | 115 of 122 |

The judge is a second model (Haiku), the same check as before, so these are comparable.

Cost: one to four questions of gold-passage hits on the dev sets. Part of that is the single-gold
scorer (an answer that quotes a second true passage is not credited) and part is questions where
the quote check removed a claim. Gain: nine to fifteen points of judged citation support.

Not yet scored on data this version has never seen.

## Fresh blind set: blind2 (2026-11-13), 100 new questions, scored once per style

Questions written blind (70 lookup, 15 multi-passage, 15 trap), every supporting passage listed.
Sonnet, deep retrieval, `claude` command, judge Haiku. Neither style was tuned on this set.

| | strict prompt | quoted |
| --- | --- | --- |
| recall@10 of the original question | 0.988 | 0.988 |
| answered with a correct citation | 0.965 | 0.953 |
| refusals on the 15 traps | 14 of 15 | 13 of 15 |
| citations judged supporting their claim | 0.831 | 0.958 |
| answers with every citation supported | 65 of 85 | 80 of 86 |

Quoted answers cost about one point of correct-citation rate and one trap refusal, and gain 13
points of judged citation support (0.831 to 0.958) and 15 more fully supported answers.
