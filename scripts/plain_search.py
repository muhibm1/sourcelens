"""The search tool a plain model gets for the comparison: one query in, ten articles out.

It runs the local hybrid search (BM25 and dense over passages, fused) with no model, groups the
hits by article, and prints each article's slug, title and best passage (400 characters). Every
call is appended to a log so the run can be audited.

    python scripts/plain_search.py --question-id exp-0001 "how do I cancel my plan"
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from sourcelens import store
from sourcelens.bm25 import lexemes
from sourcelens.retrieve import Retriever, rrf

INDEX = Path(os.environ.get("SOURCELENS_INDEX", "/tmp/wixrun/index"))
LOG = Path(os.environ.get("PLAIN_SEARCH_LOG", "/tmp/wixrun/plain/search-log.jsonl"))


def main() -> int:
    """Search once and print the top ten articles."""
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--question-id", required=True)
    a = p.parse_args()
    with store.connect() as con:
        r = Retriever(con, "heading+", INDEX)
        bm = [c for c, _ in r.bm25.search(lexemes(con, a.query), 30)]
        dn = [c for c, _ in r.vectors.search(r.embedder.query(a.query), 30)]
        fused = [c for c, _ in rrf([bm, dn])]
        rows = store.fetch_chunks(con, fused)
        seen: list[str] = []
        for c in fused:
            path = rows[c]["path"]
            if path in seen:
                continue
            seen.append(path)
            slug = path.rsplit("/", 1)[-1].removesuffix(".md")
            text = " ".join(rows[c]["text"].split())[:400]
            print(f"- {slug} | {rows[c]['title']}\n  {text}")
            if len(seen) == 10:
                break
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps({"t": time.time(), "id": a.question_id, "query": a.query}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
