"""The model step against a fake provider: estimates, the replay record, parsing and scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sourcelens import answer as ans
from sourcelens.eval import answers as answers_mod
from sourcelens.eval.gold import GoldAnswer, GoldItem


class FakeProvider:
    """Replies from a script keyed by a substring of the user prompt; counts calls."""

    model = "claude-haiku-5-5"

    def __init__(self, script: dict[str, str]):
        self.script = script
        self.calls = 0

    def complete(self, system: str, user: str, *, max_tokens: int) -> ans.Completion:
        """Return the first scripted reply whose key appears in the prompt."""
        self.calls += 1
        for key, text in self.script.items():
            if key in user:
                return ans.Completion(text, 100, 20)
        return ans.Completion("", 100, 0)


ROWS = [
    {
        "chunk_id": "a",
        "path": "content/handbook/finance/expenses.md",
        "heading_path": "Receipts",
        "text": "Card/Bank Statements are not an acceptable form of receipt.",
    },
    {
        "chunk_id": "b",
        "path": "content/handbook/finance/expenses.md",
        "heading_path": "Travel",
        "text": "Book travel through Navan.",
    },
]
ITEM = GoldItem(
    "exp-03",
    "Can I send a picture of my bank statement instead?",
    "lookup",
    (
        GoldAnswer(
            "content/handbook/finance/expenses.md",
            "Card/Bank Statements are not an acceptable form of receipt",
        ),
    ),
)
TRAP = GoldItem("trap-01", "Does the company pay my gym fees?", "trap", ())


def test_estimate_prices_a_known_model_and_counts_rewrite_calls():
    """Two calls per question with rewriting, one without; dollars follow the price table."""
    with_rw = ans.estimate(51, 7500, model="claude-haiku-5-5", rewrite_step=True)
    without = ans.estimate(51, 7500, model="claude-haiku-5-5", rewrite_step=False)
    assert with_rw["calls"] == 102 and without["calls"] == 51
    assert with_rw["dollars"] > without["dollars"] > 0
    assert with_rw["priced"] and not ans.estimate(1, 1, model="unknown", rewrite_step=False)["priced"]
    assert ans.cost("claude-haiku-5-5", 1_000_000, 1_000_000) == pytest.approx(0.60)


def test_answer_parses_citations_in_range_and_refusal():
    """Distinct in-range [n] in order; the exact refusal line sets refused."""
    p = FakeProvider({"Question:": "Bank statements are not accepted [1]. See also [1] and [9]."})
    a = ans.answer(p, ITEM.question, ROWS)
    assert a.citations == [1] and not a.refused
    p = FakeProvider({"Question:": ans.REFUSAL})
    assert ans.answer(p, TRAP.question, ROWS).refused


def test_rewrite_falls_back_to_the_question_on_an_empty_reply():
    """An empty or refused completion must not blank the query."""
    q, _ = ans.rewrite(FakeProvider({}), "my question")
    assert q == "my question"
    q, _ = ans.rewrite(FakeProvider({"my question": "receipt rules\nsecond line"}), "my question")
    assert q == "receipt rules"


def test_replay_records_then_serves_without_the_inner_provider(tmp_path: Path):
    """The second provider has no inner and still answers; the record is one JSON line per prompt."""
    inner = FakeProvider({"hello": "world"})
    rec = tmp_path / "r.jsonl"
    first = ans.ReplayProvider(rec, inner)
    c1 = first.complete("sys", "hello", max_tokens=10)
    c1b = first.complete("sys", "hello", max_tokens=10)
    assert inner.calls == 1 and c1.text == "world" and c1b.cached
    replay = ans.ReplayProvider(rec, None)
    assert replay.model == "claude-haiku-5-5"
    assert replay.complete("sys", "hello", max_tokens=10).text == "world"
    with pytest.raises(LookupError):
        replay.complete("sys", "unseen", max_tokens=10)
    assert len(rec.read_text().splitlines()) == 1
    assert json.loads(rec.read_text())["stop_reason"] == "end_turn"


def test_ledger_excludes_replayed_calls():
    """Cached completions count as cached, not as spend."""
    led = ans.Ledger("claude-haiku-5-5")
    led.add(ans.Completion("x", 1000, 100))
    led.add(ans.Completion("x", 1000, 100, cached=True))
    assert led.calls == 1 and led.cached == 1
    assert led.dollars() == pytest.approx((1000 * 0.10 + 100 * 0.50) / 1e6)


def test_run_scores_citations_refusals_and_rewrite_recall():
    """Rewriting moves the gold row into the top k; the citation is checked against the anchor."""

    def retrieve(q: str) -> list[dict]:
        return ROWS if "receipt" in q else list(reversed(ROWS))

    p = FakeProvider(
        {
            "Passages:\n\n[1] (finance/expenses.md > Receipts)": "Not accepted [1].",
            "Passages:\n\n[1] (finance/expenses.md > Travel)": ans.REFUSAL,
            "bank statement": "Is a bank statement an acceptable receipt?",
            "gym": "gym membership reimbursement",
        }
    )
    s = answers_mod.run([ITEM, TRAP], retrieve, p, k=1, rewrite_step=True)
    assert s.scored == 1 and s.traps == 1
    assert s.recall_original == 0.0 and s.recall_rewritten == 1.0
    assert s.answered_with_correct_citation == 1.0 and s.citation_precision == 1.0
    assert s.false_refusals == 0 and s.trap_refusals == 1
    assert s.ledger["calls"] == 4 and s.ledger["dollars"] > 0
    assert "refusals on traps                    1 of 1" in answers_mod.render(s)


def test_cli_provider_builds_a_toolless_call_and_reads_its_json(monkeypatch):
    """The command has no tools and our system prompt; usage sums cached tokens; an error reply raises."""
    import subprocess

    calls = []

    class R:
        returncode = 0
        stdout = json.dumps(
            {
                "result": "Bank statements are not accepted [1].",
                "is_error": False,
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 3,
                    "cache_creation_input_tokens": 100,
                    "cache_read_input_tokens": 50,
                    "output_tokens": 9,
                },
            }
        )

    def fake_run(cmd, **kw):
        calls.append((cmd, kw))
        return R()

    monkeypatch.setattr(ans.shutil, "which", lambda b: "/usr/bin/claude")
    monkeypatch.setattr(subprocess, "run", fake_run)
    p = ans.CliProvider("claude-haiku-5-5")
    c = p.complete("SYS", "the question", max_tokens=10)
    cmd, kw = calls[0]
    assert cmd[cmd.index("--tools") + 1] == "" and cmd[cmd.index("--system-prompt") + 1] == "SYS"
    assert kw["input"] == "the question" and "the question" not in cmd
    assert c.text.startswith("Bank") and c.input_tokens == 153 and c.output_tokens == 9
    assert not p.billed
    R.stdout = json.dumps({"result": "Authentication error", "is_error": True})
    with pytest.raises(RuntimeError):
        p.complete("SYS", "q", max_tokens=10)


def test_ledger_on_a_subscription_route_counts_tokens_but_no_dollars():
    """Calls and tokens are kept; dollars are zero and the report says it was not billed."""
    led = ans.Ledger("claude-haiku-5-5", billed=False)
    led.add(ans.Completion("x", 1000, 100))
    assert led.calls == 1 and led.dollars() == 0.0 and led.as_dict()["billed"] is False


def test_combine_keeps_what_the_original_found_and_adds_what_the_rewrite_found():
    """Interleaved, the original's top row stays first and the rewrite's top row is second."""

    def retrieve(q: str) -> list[dict]:
        return list(reversed(ROWS)) if "receipt" not in q else ROWS

    p = FakeProvider({"bank statement": "receipt rules", "Passages:": "Not accepted [2]."})
    s = answers_mod.run([ITEM], retrieve, p, k=2, rewrite_step=True, combine=True)
    assert s.recall_original == 1.0 and s.recall_rewritten == 1.0
    assert s.per_question[0]["rank_rewritten"] == 2


QROWS = [
    {
        "chunk_id": "a",
        "path": "content/handbook/finance/expenses.md",
        "heading_path": "Receipts",
        "text": "Card/Bank Statements are **not** an acceptable form of receipt. Submit within 30 days.",
    },
    {
        "chunk_id": "b",
        "path": "content/handbook/finance/expenses.md",
        "heading_path": "Travel",
        "text": "Book travel through Navan.",
    },
]


def _quoted(claims: list[dict]) -> ans.Answer:
    """Run the quoted answer path against a scripted JSON reply."""
    p = FakeProvider({"Question": json.dumps({"claims": claims})})
    return ans.answer(p, "Question: anything", QROWS, ans.ANSWER_SYSTEM_QUOTED)


def test_quoted_claim_with_a_real_quote_is_kept_and_cited():
    """A claim whose quote is in its passage (markdown, case ignored) survives as an [n] citation."""
    a = _quoted(
        [
            {
                "text": "A bank statement is not accepted.",
                "passage": 1,
                "quote": "statements are not an acceptable form of receipt",
            }
        ]
    )
    assert a.citations == [1] and not a.refused and a.text.endswith("[1].")
    assert a.claims[0]["verified"] is True


def test_quoted_claim_with_an_invented_quote_is_dropped():
    """A quote that is not in its passage fails and leaves nothing to cite."""
    a = _quoted([{"text": "Use Navan.", "passage": 1, "quote": "Book travel through Navan"}])
    assert a.refused and a.citations == []
    assert a.claims[0]["reason"] == "quote not in passage"


def test_quoted_claim_with_a_number_the_passage_lacks_is_kept_but_flagged():
    """A true quote keeps its claim, and a number found nowhere is recorded for the reader."""
    a = _quoted([{"text": "Submit within 60 days.", "passage": 1, "quote": "Submit within 30 days"}])
    assert not a.refused and a.citations == [1]
    assert "number not in passage or question: 60" in a.claims[0]["reason"]


def test_quoted_answer_keeps_the_good_claims_and_drops_the_bad_one():
    """Only the verified claims reach the answer text and the citation list."""
    a = _quoted(
        [
            {
                "text": "Statements are not accepted.",
                "passage": 1,
                "quote": "not an acceptable form of receipt",
            },
            {"text": "Pay by cash.", "passage": 2, "quote": "pay by cash at the desk"},
        ]
    )
    assert a.citations == [1] and "cash" not in a.text and len(a.claims) == 2


def test_quoted_short_quote_bad_passage_and_bad_json_are_all_refused():
    """A short quote, a bad passage number and a reply that is not JSON never give a citation."""
    assert _quoted([{"text": "x", "passage": 1, "quote": "receipt"}]).refused
    assert _quoted([{"text": "x", "passage": 9, "quote": "Book travel through Navan"}]).refused
    p = FakeProvider({"Question": "Not in the handbook."})
    assert ans.answer(p, "Question: q", QROWS, ans.ANSWER_SYSTEM_QUOTED).refused


def test_quoted_empty_claims_is_a_refusal():
    """The model saying no passage states the fact is a plain refusal."""
    assert _quoted([]).refused


def test_quoted_numbers_from_the_question_and_equal_decimals_pass():
    """A number from the question, a spelled-out number and .20 against 0.20 are not invented."""
    rows = [
        {
            "chunk_id": "c",
            "path": "p.md",
            "heading_path": "",
            "text": "An increase of .20 or more needs approval. Five days notice.",
        }
    ]
    p = FakeProvider(
        {
            "Question": json.dumps(
                {
                    "claims": [
                        {
                            "text": "A 0.20 increase needs approval.",
                            "passage": 1,
                            "quote": "increase of .20 or more needs approval",
                        },
                        {
                            "text": "For your 3 weeks away, give five days notice.",
                            "passage": 1,
                            "quote": "Five days notice",
                        },
                    ]
                }
            )
        }
    )
    a = ans.answer(p, "Question: I will be away 3 weeks?", rows, ans.ANSWER_SYSTEM_QUOTED)
    assert [c["verified"] for c in a.claims] == [True, True]
