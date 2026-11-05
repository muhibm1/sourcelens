"""The permission filter: the policy, the allowed sets in each arm, and the leak scoring."""

from __future__ import annotations

import numpy as np

from marginalia import access
from marginalia.bm25 import BM25
from marginalia.eval import access as access_eval
from marginalia.eval.gold import GoldAnswer, GoldItem
from marginalia.vectors import VectorIndex

POLICY = access.Policy({"finance": ("finance", "managers"), "legal": ("legal",)})
FIN = "content/handbook/finance/expenses.md"
LEG = "content/handbook/legal/privacy.md"
PUB = "content/handbook/about/values.md"
ROWS = {
    "f1": {"path": FIN, "text": "Receipts are required over $50."},
    "l1": {"path": LEG, "text": "Personal data is retained for one year."},
    "p1": {"path": PUB, "text": "We value transparency."},
}
ITEM = GoldItem("exp-01", "receipts?", "lookup", (GoldAnswer(FIN, "Receipts are required over $50"),))
PUBLIC_ITEM = GoldItem("val-01", "values?", "lookup", (GoldAnswer(PUB, "We value transparency"),))


def test_policy_reads_by_section_and_everyone_reads_unlisted_sections():
    """A listed section needs one of its groups; an unlisted one is open; everyone is always a member."""
    assert POLICY.can_read(frozenset({"everyone", "finance"}), "finance")
    assert not POLICY.can_read(frozenset({"everyone", "legal"}), "finance")
    assert POLICY.can_read(frozenset({"everyone"}), "about")
    assert POLICY.readable_sections(frozenset({"everyone", "legal"}), ("about", "finance", "legal")) == (
        "about",
        "legal",
    )
    assert access.section_of(FIN) == "finance"
    assert access.prefixes(("finance",)) == ["content/handbook/finance/%"]
    assert access.parse_groups("finance, managers") == frozenset({"everyone", "finance", "managers"})
    assert access.parse_groups(None) is None
    assert POLICY.groups == ("everyone", "finance", "legal", "managers")


def test_groups_for_a_question_splits_readers_from_the_rest():
    """Readers of the answer page are authorised, the rest denied; a public page denies nobody."""
    auth, denied = access_eval.groups_for(POLICY, ITEM)
    assert auth == frozenset({"everyone", "finance", "managers"})
    assert denied == frozenset({"everyone", "legal"})
    assert access_eval.groups_for(POLICY, PUBLIC_ITEM) == (frozenset({"everyone"}), frozenset())


def test_bm25_and_dense_arms_rank_only_the_allowed_ids():
    """A forbidden chunk never takes a rank, so the allowed ones move up rather than being cut."""
    idx = BM25([("f1", ["receipt"]), ("l1", ["receipt", "data"]), ("p1", ["value"])])
    assert [cid for cid, _ in idx.search(["receipt"], 5)] == ["f1", "l1"]
    assert [cid for cid, _ in idx.search(["receipt"], 5, allowed={"l1", "p1"})] == ["l1"]
    assert idx.search(["receipt"], 5, allowed=set()) == []
    m = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    v = VectorIndex(["f1", "l1", "p1"], m / np.linalg.norm(m, axis=1, keepdims=True), "m")
    q = np.array([1.0, 0.0], dtype=np.float32)
    assert [cid for cid, _ in v.search(q, 2)] == ["f1", "l1"]
    assert [cid for cid, _ in v.search(q, 2, allowed={"l1", "p1"})] == ["l1", "p1"]
    assert v.search(q, 2, allowed=set()) == []


def _stages_with_filter(leaky: bool):
    """A fake retriever: filters by the policy unless `leaky`, in which case the denied run sees finance."""

    def stages(question: str, groups: frozenset[str] | None) -> dict[str, list[str]]:
        ids = ["f1", "l1", "p1"]
        if groups is not None and not leaky:
            ids = [c for c in ids if POLICY.can_read(groups, access.section_of(ROWS[c]["path"]))]
        return {"bm25": ids, "dense": ids, "fused": ids}

    return stages


def test_run_counts_leaks_and_surfaced_gold_and_reports_clean_otherwise():
    """A filter that works is clean with full authorised recall; one that does not leaks at every stage."""
    s = access_eval.run([ITEM, PUBLIC_ITEM], _stages_with_filter(False), ROWS.__getitem__, POLICY, k=5)
    assert s.scored == 2 and s.denied_runs == 1 and s.clean
    assert s.recall_open == 1.0 and s.recall_authorised == 1.0
    assert "clean" in access_eval.render(s)
    s = access_eval.run([ITEM], _stages_with_filter(True), ROWS.__getitem__, POLICY, k=5)
    assert not s.clean and s.gold_surfaced == 1
    assert s.leaked_chunks == 3  # f1 in each of three stages; l1 is the denied asker's own section
    assert s.per_question[0]["leaks"][0] == {"stage": "bm25", "rank": 1, "chunk_id": "f1", "path": FIN}
    assert "LEAK" in access_eval.render(s)
