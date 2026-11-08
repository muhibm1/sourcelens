"""Gold loading rules and the metrics' arithmetic."""

import json

import pytest

from sourcelens.eval import gold, metrics


def _write(tmp_path, rows):
    p = tmp_path / "g.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_gold_rejects_bad_shapes(tmp_path):
    """A trap with answers, a multi with one answer and a duplicate id are all refused."""
    with pytest.raises(ValueError):
        gold.load(
            _write(
                tmp_path,
                [{"id": "t", "question": "q", "kind": "trap", "answers": [{"path": "a", "anchor": "b"}]}],
            )
        )
    with pytest.raises(ValueError):
        gold.load(
            _write(
                tmp_path,
                [{"id": "m", "question": "q", "kind": "multi", "answers": [{"path": "a", "anchor": "b"}]}],
            )
        )
    with pytest.raises(ValueError):
        gold.load(
            _write(
                tmp_path,
                [
                    {"id": "d", "question": "q", "kind": "lookup", "answers": [{"path": "a", "anchor": "b"}]},
                    {"id": "d", "question": "q", "kind": "lookup", "answers": [{"path": "a", "anchor": "b"}]},
                ],
            )
        )


def test_match_ignores_whitespace_and_case_but_needs_the_path():
    """An anchor matches across line breaks and case; the wrong file never matches."""
    item = gold.GoldItem("q", "?", "lookup", (gold.GoldAnswer("a.md", "Fourteen days ahead"),))
    assert item.matches("a.md", "book\nfourteen   DAYS ahead") == [0]
    assert item.matches("b.md", "fourteen days ahead") == []


def test_metrics_per_stage():
    """recall, coverage and MRR follow from where the gold passages sit."""
    one = gold.GoldItem("one", "?", "lookup", (gold.GoldAnswer("a", "x"),))
    two = gold.GoldItem("two", "?", "multi", (gold.GoldAnswer("a", "x"), gold.GoldAnswer("b", "y")))
    trap = gold.GoldItem("trap", "?", "trap", ())
    rows = {
        "c1": {"path": "a", "text": "x"},
        "c2": {"path": "b", "text": "y"},
        "c3": {"path": "c", "text": "z"},
    }
    r1 = metrics.score_question(one, {"fused": ["c3", "c1"]}, rows.__getitem__)
    r2 = metrics.score_question(two, {"fused": ["c1", "c3", "c3", "c3", "c3", "c2"]}, rows.__getitem__)
    r3 = metrics.score_question(trap, {"fused": ["c1"]}, rows.__getitem__)
    s = metrics.summarise([r1, r2, r3], ("fused",))["stages"]["fused"]
    assert s["recall@1"] == 0.5 and s["recall@3"] == 1.0
    assert s["coverage@5"] == 0.75  # one: 1/1, two: 1/2
    assert s["coverage@10"] == 1.0
    assert s["mrr@10"] == round((0.5 + 1.0) / 2, 4)
    assert s["missed"] == []
    assert metrics.by_kind([r1, r2, r3], "fused", k=1) == {
        "lookup": {"n": 1, "hit": 0, "recall@1": 0.0},
        "multi": {"n": 1, "hit": 1, "recall@1": 1.0},
    }
