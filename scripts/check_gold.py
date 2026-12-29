"""Checks that the gold sets are well formed and that the held-out set is the pinned one."""

import hashlib
import json
import pathlib

for f in ("gold/dev.jsonl", "gold/dev2.jsonl", "gold/dev3.jsonl", "gold/multi.jsonl", "gold/heldout.jsonl"):
    rows = [json.loads(line) for line in pathlib.Path(f).read_text().splitlines() if line.strip()]
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), f"{f}: duplicate ids"
    for r in rows:
        assert r["kind"] in {"lookup", "multi", "temporal", "trap"}, r
        assert (r["kind"] == "trap") == (not r.get("answers")), r["id"]
pin = pathlib.Path("gold/heldout.sha256").read_text().split()[0]
assert pin == hashlib.sha256(pathlib.Path("gold/heldout.jsonl").read_bytes()).hexdigest()
print("gold ok")
