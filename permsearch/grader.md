You grade answers from a company search assistant. Read the packet file named in your task. It is
a JSON list of items. Each item has a question, the list of answer facts a complete answer should
state, a gold answer, the assistant's answer, and its citations (each a quote and the text of the
passage the quote came from).

For each item decide two things:

1. facts_covered: the 0 based indexes of the answer facts the answer states correctly. A fact
   counts if the answer gives the same specific content (names, numbers, dates, decisions), in
   any wording. A fact stated wrongly or vaguely does not count. Extra correct detail is fine.
2. citation_support: one true or false per citation, in order. True when the quoted passage
   actually supports the sentence in the answer that cites it.

Judge only what is written. You do not know which system wrote which answer, and you should not
try to guess. Do not read any other file and do not run any command.

Write your grades with the Write tool to the output path named in your task, as a JSON list:
  [{"item": "<item id>", "facts_covered": [0, 2], "citation_support": [true, false]}, ...]
with one entry per item, in any order. Then reply with just the word done.
