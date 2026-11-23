"""How debatable is an outside answer key? A blind second labeler, on practice questions only.

For each question, the labeler sees the question, the expert's answer, and a shuffled set of
articles: the ones the key lists and the ones a system returned in its top five, unmarked. It says
which articles a support agent would need to write that answer. Nothing here changes the key or
the primary score; the result is reported beside them.

    python scripts/key_ceiling.py prepare --report <eval-wixqa report> --source <WixQA folder> \
        --corpus <corpus> --out <items folder>
    python scripts/key_ceiling.py score --report <same report> --labels <labels folder>
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sourcelens import wixqa

SYSTEM = (
    "You are a senior support agent checking which help center articles are needed to answer a "
    "customer. You get the customer's question, the answer an expert gave, and several lettered "
    "articles (title and opening text). Mark the articles a support agent would need to open to "
    "write that answer: an article is needed if it states something the answer relies on. If two "
    "articles state the same thing (for example the same steps for two editors), mark the one that "
    "fits the question better, or both if neither is better. Use only what is shown. Reply with "
    'JSON only: {"needed": ["A", ...]}.'
)


def prepare(report: Path, source: Path, corpus: Path, out: Path, chars: int) -> None:
    """Write one prompt file per question, articles shuffled by a hash so the key is not visible."""
    rep = json.loads(report.read_text())
    qs = {q.id: q for q in wixqa.load_questions(source / f"wixqa_{rep['set']}/test.jsonl", rep["set"][:3])}
    by_id = {
        meta["id"]: (path, meta) for path, meta in json.loads((corpus / "articles.json").read_text()).items()
    }
    out.mkdir(parents=True, exist_ok=True)
    for r in rep["per_question"]:
        q = qs[r["id"]]
        cands = sorted(
            set(r["needed"]) | set(r["top5"]), key=lambda a: hashlib.sha256((q.id + a).encode()).hexdigest()
        )
        letters = {}
        parts = []
        for i, a in enumerate(cands):
            path, _ = by_id[a]
            text = (corpus / path).read_text(encoding="utf-8")
            title = text.split('title: "', 1)[1].split('"', 1)[0] if 'title: "' in text else ""
            body = " ".join(text.split("---", 2)[-1].split())[:chars]
            letter = chr(65 + i)
            letters[letter] = a
            parts.append(f"[{letter}] {title}\n{body}")
        user = f"Question: {q.question}\n\nExpert answer:\n{q.answer}\n\nArticles:\n\n" + "\n\n".join(parts)
        (out / f"{q.id}.txt").write_text(f"=== SYSTEM PROMPT ===\n{SYSTEM}\n\n=== USER MESSAGE ===\n{user}\n")
        (out / f"{q.id}.letters.json").write_text(json.dumps(letters))


def score(report: Path, labels: Path) -> dict:
    """Agreement with the key, and how many misses the labeler would have accepted."""
    rep = json.loads(report.read_text())
    agree = key_needed = 0
    misses = accepted = 0
    full_hit = 0
    n = 0
    for r in rep["per_question"]:
        f = labels / f"{r['id']}.reply.txt"
        if not f.exists():
            continue
        letters = json.loads((labels / f"{r['id']}.letters.json").read_text())
        raw = f.read_text()
        try:
            picked = {
                letters[x]
                for x in json.loads(raw[raw.index("{") : raw.rindex("}") + 1])["needed"]
                if x in letters
            }
        except (ValueError, KeyError):
            continue
        n += 1
        key = set(r["needed"])
        top = set(r["top5"])
        key_needed += len(key)
        agree += len(key & picked)
        if not key <= top:
            misses += 1
            # The labeler's own needed set is fully inside the top five: the miss is a key choice.
            if picked and picked <= top:
                accepted += 1
        if (key <= top) or (picked and picked <= top):
            full_hit += 1
    return {
        "questions": n,
        "key_articles_the_labeler_also_marked": round(agree / max(key_needed, 1), 3),
        "questions_missing_a_key_article": misses,
        "of_those_labeler_needs_only_returned_articles": accepted,
        "all@5_if_either_key_or_labeler_counts": round(full_hit / max(n, 1), 3),
    }


def main() -> int:
    """Parse the command line and run one step."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["prepare", "score"])
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--chars", type=int, default=2500)
    a = p.parse_args()
    if a.step == "prepare":
        prepare(a.report, a.source, a.corpus, a.out, a.chars)
    else:
        print(json.dumps(score(a.report, a.labels), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
