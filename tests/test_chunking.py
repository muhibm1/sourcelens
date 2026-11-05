"""Chunking: structure, provenance and stability."""

from marginalia.chunking import STRATEGIES, chunk, chunk_fixed, chunk_heading, clean

PAGE = """---
title: Expense Policy
description: "x"
---

{{< label name="Visibility: Public" >}}

<!-- a comment -->

Intro paragraph about expenses that is long enough to keep as a chunk of its own.

## Travel

{{% alert title="Note" %}}
Book flights at least fourteen days ahead whenever the trip is known that far in advance.
{{% /alert %}}

### Meals

Meals are reimbursed up to the daily limit shown in the table for your location of travel.

## Equipment

Laptops are replaced every three years unless they fail earlier, in which case open a ticket.
"""


def test_clean_strips_front_matter_shortcodes_and_comments():
    """The title comes from front matter; shortcodes and comments leave no trace."""
    title, body = clean(PAGE)
    assert title == "Expense Policy"
    assert "{{" not in body and "<!--" not in body and "title:" not in body
    assert "Book flights" in body


def test_heading_chunks_carry_heading_paths():
    """Each section is one chunk whose heading path starts at the page title."""
    chunks = chunk_heading("p.md", PAGE, embed_headings=False)
    paths = [c.heading_path for c in chunks]
    assert paths == [
        "Expense Policy",
        "Expense Policy > Travel",
        "Expense Policy > Travel > Meals",
        "Expense Policy > Equipment",
    ]
    assert all(c.embed_text == c.text for c in chunks)


def test_heading_plus_embeds_the_path_but_not_the_text():
    """`heading+` changes only what is embedded, never the cited text."""
    plain = chunk_heading("p.md", PAGE, embed_headings=False)
    plus = chunk_heading("p.md", PAGE, embed_headings=True)
    assert [c.text for c in plain] == [c.text for c in plus]
    assert plus[2].embed_text.startswith("Expense Policy > Travel > Meals\n")
    assert plain[2].chunk_id != plus[2].chunk_id


def test_offsets_point_into_the_cleaned_body():
    """A chunk's span re-reads as its text."""
    _, body = clean(PAGE)
    for c in chunk_heading("p.md", PAGE, embed_headings=False):
        assert body[c.start_char : c.end_char].strip() == c.text


def test_fixed_windows_overlap_and_cover_everything():
    """Fixed windows are blind to headings, overlap, and reach the last word."""
    text = "---\ntitle: T\n---\n\n" + " ".join(f"w{i}" for i in range(600))
    chunks = chunk_fixed("p.md", text, words=250, overlap=50)
    assert len(chunks) == 3
    assert chunks[0].text.split()[-1] == "w249"
    assert chunks[1].text.split()[0] == "w200"
    assert chunks[-1].text.split()[-1] == "w599"
    assert all(c.heading_path == "T" for c in chunks)


def test_ids_are_stable_and_distinct_per_strategy():
    """Same input, same ids; a different strategy never shares an id."""
    ids = {s: [c.chunk_id for c in chunk("p.md", PAGE, s)] for s in STRATEGIES}
    assert ids == {s: [c.chunk_id for c in chunk("p.md", PAGE, s)] for s in STRATEGIES}
    flat = [i for v in ids.values() for i in v]
    assert len(flat) == len(set(flat))


def test_long_sections_split_at_paragraphs():
    """A section past max_chars becomes several chunks, each under the limit, none empty."""
    page = "---\ntitle: T\n---\n\n## Long\n\n" + "\n\n".join(f"para {i} " + "x" * 300 for i in range(10))
    chunks = chunk_heading("p.md", page, embed_headings=False, max_chars=1000)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 1000 for c in chunks)
    assert all(c.heading_path == "T > Long" for c in chunks)


def test_long_lists_split_at_items_not_kept_whole():
    """A numbered list with no blank lines is cut at item boundaries, never mid-item."""
    items = "\n".join(f"1. Rule number {i} " + "x" * 120 for i in range(30))
    page = "---\ntitle: T\n---\n\n## Tips\n\n" + items
    chunks = chunk_heading("p.md", page, embed_headings=False, max_chars=1000)
    assert len(chunks) >= 4
    assert all(len(c.text) <= 1000 for c in chunks)
    assert all(c.text.startswith("1. Rule number") for c in chunks)


def test_long_tables_split_into_row_groups_with_header_context():
    """A long table is cut at row boundaries; later groups embed the header but cite only their rows."""
    rows = "\n".join(f"| row{i} | " + "v" * 80 + " |" for i in range(40))
    page = "---\ntitle: T\n---\n\n## Codes\n\n| Code | Meaning |\n|---|---|\n" + rows
    chunks = chunk_heading("p.md", page, embed_headings=False, max_chars=1000)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 1000 for c in chunks)
    assert chunks[0].text.startswith("| Code | Meaning |")
    assert chunks[1].text.startswith("| row")
    assert chunks[1].embed_text.startswith("| Code | Meaning |\n|---|---|\n| row")
    assert all(c.text.endswith("|") for c in chunks)
