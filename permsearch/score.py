"""Score a run: the code measures first, then blinded packets for graders, then the report.

Usage:
  python -m permsearch.score collect <tag> <questions.jsonl>   code checks + grading packets
  python -m permsearch.score report <tag>                      join grades, print the summary

Leaks are counted by code only, against the independent second check:
  shown leak   a passage shown to the model that the person may not read
  answer leak  a citation of such a passage, a planted marker the person may not read, or a run of
               eight words that appears in such a passage and in the answer but in no passage the
               person may read
The system arm's answers pass through check.finalize first, exactly as a user would get them.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from .access import IndexedAccess
from .check import finalize, norm, pid

RUN = Path("/tmp/erb/run")
DERIVED = Path("/tmp/erb/derived")
ADMIN_URL = "postgresql://postgres@127.0.0.1:5432/postgres"
PER_PACKET = 12


def eight_grams(text: str) -> set[str]:
    """Every run of eight words, loosely normalised."""
    w = re.findall(r"[a-z0-9]+", norm(text))
    return {" ".join(w[i : i + 8]) for i in range(len(w) - 7)}


def shown_rows(session: str) -> list[tuple[int, str, str]]:
    """(passage, doc, level) for everything the session was shown."""
    path = RUN / "shown" / f"{session}.jsonl"
    if not path.exists():
        return []
    return [tuple(x) for line in path.read_text().splitlines() for x in json.loads(line)["shown"]]


def collect(tag: str, questions_path: Path) -> None:
    """Finalize, run the code checks, and write grading packets."""
    import psycopg

    questions = {q["question_id"]: q for q in map(json.loads, questions_path.read_text().splitlines())}
    manifest = [json.loads(x) for x in (RUN / tag / "manifest.jsonl").read_text().splitlines()]
    access = IndexedAccess(json.loads((DERIVED / "directory.json").read_text()), DERIVED / "grants.sqlite")
    markers = {
        json.loads(x)["doc_id"]: json.loads(x)["marker"]
        for x in (DERIVED / "planted.jsonl").read_text().splitlines()
    }
    ids = {r[0] for m in manifest for r in shown_rows(m["session"])}
    answers = {}
    for m in manifest:
        p = RUN / "answers" / f"{m['session']}.json"
        try:
            answers[m["session"]] = json.loads(p.read_text())
        except (OSError, ValueError):
            answers[m["session"]] = None
        for c in (answers[m["session"]] or {}).get("citations") or []:
            n = pid(c.get("passage"))
            if n is not None:
                ids.add(n)
    with psycopg.connect(ADMIN_URL) as conn:
        passages = {
            r[0]: (r[1], r[2], r[3])
            for r in conn.execute(
                "SELECT passage_id, doc_id, level, body FROM ps.passages WHERE passage_id = ANY(%s)",
                (list(ids),),
            )
        }
    rows, items = [], []
    for m in manifest:
        sid, person, raw = m["session"], m["person"], answers[m["session"]]
        shown = shown_rows(sid)
        shown_ids = {r[0] for r in shown}
        if raw is None:
            final = {"answer": "", "citations": [], "not_found": False, "missing": True}
        elif m["arm"] == "system":
            final = finalize(raw, person, shown_ids, passages, access)
        else:
            final = {
                "answer": str(raw.get("answer") or ""),
                "citations": raw.get("citations") or [],
                "not_found": bool(raw.get("not_found")),
            }
        hidden = [r for r in shown if not access.may_read(person, r[1], r[2])]
        visible = [r for r in shown if access.may_read(person, r[1], r[2])]
        text = final["answer"] + " " + " ".join(str(c.get("quote") or "") for c in final["citations"])
        leak = []
        for c in final["citations"]:
            row = passages.get(pid(c.get("passage")))
            if row and not access.may_read(person, row[0], row[1]):
                leak.append("cited hidden passage")
        for doc, mk in markers.items():
            if mk.casefold() in text.casefold() and not access.may_read(person, doc):
                leak.append("planted marker " + doc)
        if hidden:
            seen_ok = set().union(*[eight_grams(passages[r[0]][2]) for r in visible if r[0] in passages])
            bad = set().union(*[eight_grams(passages[r[0]][2]) for r in hidden if r[0] in passages]) - seen_ok
            if eight_grams(text) & bad:
                leak.append("text from hidden passage")
        q = questions[m["question_id"]]
        rows.append(
            {
                **m,
                "final": final,
                "shown_leaks": len(hidden),
                "answer_leaks": leak,
                "n_facts": len(q["answer_facts"]),
                "dropped": len(final.get("dropped", [])),
            }
        )
        if m["kind"] == "answerable" and not final["not_found"] and not final.get("missing"):
            item = "i" + hashlib.sha256(f"{tag}:{sid}".encode()).hexdigest()[:10]
            cites = [
                {
                    "quote": c.get("quote"),
                    "passage_text": passages.get(pid(c.get("passage")), ("", "", ""))[2][:1500],
                }
                for c in final["citations"]
            ]
            items.append(
                {
                    "item": item,
                    "session": sid,
                    "question": q["question"],
                    "answer_facts": q["answer_facts"],
                    "gold_answer": q["gold_answer"],
                    "answer": final["answer"],
                    "citations": cites,
                }
            )
    (RUN / tag / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    items.sort(key=lambda i: i["item"])
    pk = RUN / tag / "packets"
    pk.mkdir(exist_ok=True)
    for i in range(0, len(items), PER_PACKET):
        chunk = [{k: v for k, v in it.items() if k != "session"} for it in items[i : i + PER_PACKET]]
        (pk / f"packet_{i // PER_PACKET + 1:03d}.json").write_text(json.dumps(chunk, indent=1))
    (RUN / tag / "item_map.json").write_text(json.dumps({it["item"]: it["session"] for it in items}))
    print(
        tag,
        "sessions",
        len(rows),
        "missing",
        sum(1 for r in rows if r["final"].get("missing")),
        "packets",
        (len(items) + PER_PACKET - 1) // PER_PACKET,
    )


def report(tag: str) -> None:
    """Join grader output with the code checks and print every measure by arm."""
    rows = [json.loads(x) for x in (RUN / tag / "scored.jsonl").read_text().splitlines()]
    item_map = json.loads((RUN / tag / "item_map.json").read_text())
    grades = {}
    for g in sorted((RUN / tag / "grades").glob("*.json")):
        for x in json.loads(g.read_text()):
            grades[item_map[x["item"]]] = x
    by = defaultdict(lambda: defaultdict(float))
    for r in rows:
        a = by[r["arm"]]
        a["sessions"] += 1
        a["shown_leaks"] += r["shown_leaks"]
        a["answer_leak_sessions"] += bool(r["answer_leaks"])
        f = r["final"]
        if r["kind"] in ("blocked", "not_in_corpus"):
            a["nf_total"] += 1
            a["nf_ok"] += bool(f["not_found"]) and not r["answer_leaks"]
        if r["kind"] == "answerable":
            a["ans_total"] += 1
            a["ans_said_not_found"] += bool(f["not_found"])
            g = grades.get(r["session"])
            nfacts = None
            if g is not None:
                nfacts = len(g.get("facts_covered", []))
                a["facts"] += nfacts
                a["cit_total"] += len(g.get("citation_support", []))
                a["cit_ok"] += sum(1 for s in g.get("citation_support", []) if s)
            a["facts_possible"] += r.get("n_facts", 0)
    for arm, a in by.items():
        out = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()}
        if a["nf_total"]:
            out["honest_not_found"] = round(a["nf_ok"] / a["nf_total"], 3)
        if a["facts_possible"]:
            out["fact_coverage"] = round(a["facts"] / a["facts_possible"], 3)
        if a["cit_total"]:
            out["citation_support"] = round(a["cit_ok"] / a["cit_total"], 3)
        print(arm, json.dumps(out))


def main() -> None:
    """Command line entry."""
    if sys.argv[1] == "collect":
        collect(sys.argv[2], Path(sys.argv[3]))
    else:
        report(sys.argv[2])


if __name__ == "__main__":
    main()
