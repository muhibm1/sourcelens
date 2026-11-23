"""Score the plain-model baseline: article slugs chosen by a model with a simple search tool.

Reads out-*.txt files ("exp-0001: slug, slug, ...") and the search log, maps slugs to the
benchmark's article ids through `articles.json`, and reports recall@5 the same way
`eval-wixqa` does, plus how many searches each question used and any slug that names no article.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from sourcelens.eval.wixqa import article_recall
from sourcelens.wixqa import load_questions

_LINE = re.compile(r"^(exp-\d{4})\s*:\s*(.*)$")


def main() -> None:
    """Print and write the plain-model report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    meta = json.loads((a.corpus / "articles.json").read_text())
    id_of = {p.rsplit("/", 1)[-1].removesuffix(".md"): m["id"] for p, m in meta.items()}
    picks: dict[str, list[str]] = {}
    for f in sorted(a.dir.glob("out-*.txt")):
        for line in f.read_text().splitlines():
            m = _LINE.match(line.strip())
            if m:
                picks[m.group(1)] = [s.strip() for s in m.group(2).split(",") if s.strip()]

    searches: Counter[str] = Counter()
    log = a.dir / "search-log.jsonl"
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            searches[r["id"]] += 1

    rows = []
    for q in load_questions(a.questions, "exp"):
        slugs = picks.get(q.id, [])[:5]
        ids = [id_of[s] for s in slugs if s in id_of]
        need = set(q.article_ids)
        rows.append(
            {
                "id": q.id,
                "recall@5": article_recall(ids, q.article_ids, 5),
                "any@5": float(bool(need & set(ids))),
                "all@5": float(need <= set(ids)),
                "multi": len(need) > 1,
                "searches": searches[q.id],
                "unknown_slugs": [s for s in slugs if s not in id_of],
                "answered": q.id in picks,
            }
        )

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    summary = {
        "system": "plain-opus-search",
        "questions": len(rows),
        "answered": sum(r["answered"] for r in rows),
        "recall@5": mean([r["recall@5"] for r in rows]),
        "any@5": mean([r["any@5"] for r in rows]),
        "all@5": mean([r["all@5"] for r in rows]),
        "single recall@5": mean([r["recall@5"] for r in rows if not r["multi"]]),
        "multi recall@5": mean([r["recall@5"] for r in rows if r["multi"]]),
        "searches per question": mean([float(r["searches"]) for r in rows]),
        "max searches": max(r["searches"] for r in rows),
        "unknown slugs": sum(len(r["unknown_slugs"]) for r in rows),
    }
    a.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
