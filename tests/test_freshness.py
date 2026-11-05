"""Freshness: page, chunk and gold-set deltas between two checkouts, with no git and no model."""

import json
from pathlib import Path

from marginalia import freshness
from marginalia.corpus import Manifest

PAGE = (
    "---\ntitle: Expenses\n---\n\n## Receipts\n\n"
    "Receipts are needed above fifty dollars for every claim you file.\n"
)


def _checkout(root: Path, commit: str, pages: dict[str, str]) -> Path:
    for rel, text in pages.items():
        f = root / "content/handbook" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    Manifest(
        remote="r",
        commit=commit,
        committed_at="2026-01-01T00:00:00+00:00",
        fetched_at="2026-01-02T00:00:00+00:00",
        sections=("finance", "legal"),
        files=len(pages),
    ).write(root / "manifest.json")
    return root


def test_compare_reports_pages_chunks_and_gold(tmp_path):
    """An edited page breaks the quote that changed and leaves the other; a new page adds chunk texts."""
    old = _checkout(tmp_path / "old", "a" * 40, {"finance/expenses.md": PAGE, "legal/old.md": PAGE})
    new = _checkout(
        tmp_path / "new",
        "b" * 40,
        {
            "finance/expenses.md": PAGE.replace("fifty", "seventy-five"),
            "finance/travel.md": PAGE.replace("Expenses", "Travel"),
        },
    )
    gold = tmp_path / "dev.jsonl"
    gold.write_text(
        "\n".join(
            json.dumps(r)
            for r in [
                {
                    "id": "q1",
                    "question": "?",
                    "kind": "lookup",
                    "answers": [
                        {"path": "content/handbook/finance/expenses.md", "anchor": "above fifty dollars"}
                    ],
                },
                {
                    "id": "q2",
                    "question": "?",
                    "kind": "lookup",
                    "answers": [
                        {"path": "content/handbook/finance/expenses.md", "anchor": "every claim you file"}
                    ],
                },
            ]
        )
        + "\n"
    )
    fr = freshness.compare(old, new, [gold])
    assert fr.added == ["content/handbook/finance/travel.md"]
    assert fr.removed == ["content/handbook/legal/old.md"]
    assert fr.changed == ["content/handbook/finance/expenses.md"]
    assert fr.unchanged == 0
    assert fr.gold_broken["dev.jsonl"] == ["q1"]
    assert fr.gold_on_changed_pages["dev.jsonl"] == ["q1", "q2"]
    # `heading` embeds the body alone, and the new travel page's body equals the old expenses page's,
    # so only the edited chunk is new there; `heading+` embeds the title too, so both are new.
    assert fr.total_chunks["heading"] == 2 and fr.new_chunk_texts["heading"] == 1
    assert fr.new_chunk_texts["heading+"] == 2
    text = freshness.render(fr)
    assert "1 edited" in text and "q1" in text
