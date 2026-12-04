"""Split the benchmark's 500 questions once, by a fixed formula, before anyone reads them.

Order is the SHA-256 of each question id. The first 200 are development questions, the next
150 the sealed set scored once, the last 150 a sealed reserve. Sealed files are written with
their fingerprints and are never printed. Usage: python -m permsearch.split <questions.parquet> <out dir>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

SIZES = (("dev", 200), ("sealed", 150), ("reserve", 150))


def order_key(qid: str) -> str:
    """The sort key that fixes each question's split."""
    return hashlib.sha256(("permsearch-split:" + qid).encode()).hexdigest()


def main() -> None:
    """Write dev.jsonl, sealed.jsonl, reserve.jsonl and SHA256SUMS; print only counts."""
    import pyarrow.parquet as pq

    rows = pq.read_table(sys.argv[1]).to_pylist()
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: order_key(r["question_id"]))
    start, sums = 0, []
    for name, n in SIZES:
        part = rows[start : start + n]
        start += n
        text = "".join(json.dumps(r, default=list, sort_keys=True) + "\n" for r in part)
        path = out / f"{name}.jsonl"
        path.write_text(text, encoding="utf-8")
        sums.append(f"{hashlib.sha256(text.encode()).hexdigest()}  {path.name}")
        print(name, len(part))
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")


if __name__ == "__main__":
    main()
