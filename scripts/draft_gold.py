"""Draft a larger asker-language dev set from handbook pages no other split uses.

Usage, from the repository root:
  python scripts/draft_gold.py sample 160 > /tmp/pages.txt        # seeded, stratified by section
  python scripts/draft_gold.py draft /tmp/pages.txt /tmp/drafts.jsonl
  python scripts/draft_gold.py keep /tmp/drafts.jsonl gold/dev3.jsonl
  python scripts/draft_gold.py judge gold/dev3.jsonl                # second model, drops "no"

`draft` asks a model, through the `claude` command line, for one question per page in a new
hire's words and the exact sentence that answers it. `keep` drops any draft whose anchor is not
verbatim in its page, is too short, or whose question reuses most of the anchor's words, then
numbers what is left. Pages that any existing split cites (held-out included) are never sampled,
so the new set adds pages instead of repeating them. The set is model-drafted: see
docs/retrieval-report.md for what that does and does not let it measure.
"""

import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from marginalia.answer import CliProvider
from marginalia.chunking import clean
from marginalia.eval.gold import _norm

CORPUS = Path("corpus/handbook")
SPLITS = ("dev", "dev2", "multi", "heldout")
MODEL = "claude-sonnet-5-5"
SEED = 20261106

SYSTEM = """You write evaluation questions for a search system over a company handbook.

You get one handbook page. Pick one specific, useful fact on it that a new employee would
plausibly need for their own work or situation: a rule, a limit, a deadline, who to ask,
a how-to step. Not facts about the page itself or the handbook's own upkeep. Then write the
question that employee would type, in their own everyday words. They have not read the page:
do not reuse the page's distinctive terms, names of programs, titles, or acronyms unless an
employee would already know them. One sentence, under 30 words. The question must be
answerable from the page alone and should have one clear answer.

Then copy the anchor: the shortest run of words, at least eight, copied EXACTLY from the page
text (same spelling and punctuation, no markdown symbols, within a single sentence or list
item), that contains the answer.

Reply with JSON only, no prose:
{"question": "...", "anchor": "..."}
If the page has nothing an employee would ask about (a list of links, a team roster, an empty
stub), reply {"skip": "<reason in five words>"}."""


def used_paths() -> set[str]:
    """Every page any existing split cites."""
    used = set()
    for s in SPLITS:
        for line in Path(f"gold/{s}.jsonl").read_text().splitlines():
            for a in json.loads(line).get("answers", []):
                used.add(a["path"])
    return used


def sample(n: int) -> list[str]:
    """Pages proportional to each section's size, seeded, skipping used and very short pages."""
    used = used_paths()
    by_section: dict[str, list[str]] = {}
    for f in sorted(CORPUS.rglob("*.md")):
        rel = str(f.relative_to(CORPUS))
        parts = rel.split("/")
        if rel in used or len(parts) < 4:
            continue
        if len(clean(f.read_text())[1]) < 1500:
            continue
        by_section.setdefault(parts[2], []).append(rel)
    total = sum(len(v) for v in by_section.values())
    rng = random.Random(SEED)
    out = []
    for _sec, pages in sorted(by_section.items()):
        take = max(1, round(n * len(pages) / total))
        out += rng.sample(pages, min(take, len(pages)))
    return out


def draft_one(provider: CliProvider, path: str) -> dict:
    """One model call for one page; errors are kept as rows so nothing vanishes silently."""
    title, body = clean((CORPUS / path).read_text())
    user = f"Page: {path}\nTitle: {title}\n\n{body[:14000]}"
    try:
        c = provider.complete(SYSTEM, user, max_tokens=400)
        i = c.text.find("{")
        d = json.JSONDecoder().raw_decode(c.text[i:])[0] if i >= 0 else {"error": "no JSON"}
    except Exception as e:  # noqa: BLE001 - recorded, not raised
        d = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    return {"path": path, **d}


def draft(pages_file: str, out_file: str) -> None:
    """Draft every page, four at a time, resuming past pages already in the output."""
    pages = Path(pages_file).read_text().split()
    done = set()
    if Path(out_file).exists():
        done = {json.loads(x)["path"] for x in Path(out_file).read_text().splitlines()}
    todo = [p for p in pages if p not in done]
    provider = CliProvider(MODEL)
    with ThreadPoolExecutor(4) as ex, open(out_file, "a") as f:
        for row in ex.map(lambda p: draft_one(provider, p), todo):
            f.write(json.dumps(row) + "\n")
            f.flush()


_WORD = re.compile(r"[a-z]{4,}")


def overlap(question: str, anchor: str) -> float:
    """Share of the question's words of four letters or more that also appear in the anchor."""
    q = set(_WORD.findall(question.lower()))
    a = set(_WORD.findall(anchor.lower()))
    return len(q & a) / len(q) if q else 1.0


def keep(drafts_file: str, out_file: str) -> None:
    """Keep verified drafts, number them, and print why each other draft was dropped."""
    kept, dropped = [], {}
    for line in Path(drafts_file).read_text().splitlines():
        d = json.loads(line)
        why = None
        if "skip" in d or "error" in d:
            why = "skipped" if "skip" in d else "error"
        elif len(d.get("anchor", "").split()) < 8:
            why = "anchor too short"
        elif _norm(d["anchor"]) not in _norm(clean((CORPUS / d["path"]).read_text())[1]):
            why = "anchor not verbatim"
        elif overlap(d["question"], d["anchor"]) > 0.5:
            why = "question copies the page"
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        kept.append(d)
    with open(out_file, "w") as f:
        for i, d in enumerate(kept, 1):
            item = {
                "id": f"d3-{i:03d}",
                "question": d["question"],
                "kind": "lookup",
                "answers": [{"path": d["path"], "anchor": d["anchor"]}],
                "note": f"Model-drafted ({MODEL}), anchor checked verbatim.",
            }
            f.write(json.dumps(item) + "\n")
    print(f"kept {len(kept)}; dropped {dropped}", file=sys.stderr)


JUDGE = """You check one evaluation question against the handbook passage marked as its answer.
Reply "yes" only if a reader of the passage alone could answer the question correctly and the
question is something an employee would really ask. Otherwise reply "no". One word."""


def judge(gold_file: str) -> None:
    """A second, smaller model reads each question with the text around its anchor; keep only yes."""
    provider = CliProvider("claude-haiku-5-5")
    items = [json.loads(x) for x in Path(gold_file).read_text().splitlines()]

    def ask(d: dict) -> str:
        """One yes or no for one item."""
        a = d["answers"][0]
        body = _norm(clean((CORPUS / a["path"]).read_text())[1])
        i = body.find(_norm(a["anchor"]))
        ctx = body[max(0, i - 400) : i + len(a["anchor"]) + 400]
        try:
            return provider.complete(JUDGE, f"Question: {d['question']}\n\nPassage: {ctx}", max_tokens=5).text
        except Exception as e:  # noqa: BLE001 - recorded as a no
            return f"error {type(e).__name__}"

    with ThreadPoolExecutor(4) as ex:
        verdicts = list(ex.map(ask, items))
    kept = [d for d, v in zip(items, verdicts, strict=True) if v.strip().lower().startswith("yes")]
    for d, v in zip(items, verdicts, strict=True):
        if d not in kept:
            print(f"dropped {d['id']} ({v.strip()[:20]}): {d['question']}", file=sys.stderr)
    with open(gold_file, "w") as f:
        for i, d in enumerate(kept, 1):
            d["id"] = f"d3-{i:03d}"
            d["note"] += " Judged answerable by a second model."
            f.write(json.dumps(d) + "\n")
    print(f"kept {len(kept)} of {len(items)}", file=sys.stderr)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        print("\n".join(sample(int(sys.argv[2]))))
    elif cmd == "draft":
        draft(sys.argv[2], sys.argv[3])
    elif cmd == "keep":
        keep(sys.argv[2], sys.argv[3])
    elif cmd == "judge":
        judge(sys.argv[2])
