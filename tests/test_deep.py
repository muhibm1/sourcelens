"""Deep retrieval's model steps against a fake provider: parsing, bounds, and never dropping a passage."""

from __future__ import annotations

from sourcelens import answer as ans
from sourcelens import deep


class Scripted:
    """Returns one fixed reply and remembers the last prompt."""

    model = "fake"

    def __init__(self, text: str):
        self.text = text
        self.user = ""

    def complete(self, system: str, user: str, *, max_tokens: int) -> ans.Completion:
        """The scripted reply."""
        self.user = user
        return ans.Completion(self.text, 10, 10)


ROWS = [
    {"path": "content/handbook/finance/expenses.md", "heading_path": "Receipts", "text": "a " * 500},
    {"path": "content/handbook/people-group/leave.md", "heading_path": "", "text": "Parental leave."},
    {"path": "content/handbook/legal/x.md", "heading_path": "H", "text": "Something else."},
]


def test_expand_reads_json_inside_prose():
    """A reply with text around the JSON still gives the searches, and the question comes first."""
    p = Scripted(
        'Here: {"queries": ["receipt policy", "expense proof"], "passage": "Receipts are required."}'
    )
    e, _ = deep.expand(p, "do I need proof?")
    assert e.queries == ("receipt policy", "expense proof")
    assert e.all("do I need proof?") == [
        "do I need proof?",
        "receipt policy",
        "expense proof",
        "Receipts are required.",
    ]


def test_expand_falls_back_to_the_question():
    """An unreadable reply leaves only the question as asked."""
    e, _ = deep.expand(Scripted("no json here"), "q?")
    assert e.all("q?") == ["q?"]


def test_judge_keeps_valid_distinct_picks_in_order():
    """Out-of-range, repeated and non-integer picks are dropped; order is the model's."""
    picks, _ = deep.judge(Scripted('{"ranked": [2, 2, 9, "1", 0, 1]}'), "q", ROWS)
    assert picks == [1, 0]


def test_judge_cuts_long_passages():
    """Each passage the judge sees is cut to the character budget."""
    p = Scripted('{"ranked": []}')
    deep.judge(p, "q", ROWS, chars=50)
    assert "[1] (finance/expenses.md > Receipts)" in p.user
    assert " ..." in p.user
    assert len(p.user) < 400
