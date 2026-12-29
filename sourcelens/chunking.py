"""Cut a handbook page into chunks, three ways, so the choice can be measured instead of assumed.

A chunk is the unit retrieval returns and a citation points at. Three strategies are compared,
and a fourth, `article`, keeps each page whole as the baseline a whole-document retriever uses:

- `fixed`: a sliding window of words with overlap, blind to structure. The baseline most tutorials use.
- `heading`: one chunk per heading section (title, `##`, `###`), long sections split at paragraphs.
  The text that is embedded is the body alone.
- `heading+`: the same cuts, but the embedded text is the heading path followed by the body, so a
  section whose body is boilerplate (a table of "n/a") is still found by what its heading says.

Hugo shortcodes, front matter and HTML comments are stripped first; the front matter's title
becomes the top of every heading path. Offsets are into the cleaned text, and every chunk id is a
hash of path, strategy and span, so the same corpus always yields the same ids.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from dataclasses import dataclass

STRATEGIES = ("fixed", "heading", "heading+", "article")

_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)
_TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.M)
_SHORTCODE_PAIR = re.compile(r"\{\{[<%]\s*/?\s*[\w-]+[^}]*[>%]\}\}")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.M)
_WS = re.compile(r"[ \t]+")
_BLANKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Chunk:
    """One retrievable passage with the provenance a citation needs."""

    chunk_id: str
    strategy: str
    path: str
    title: str
    heading_path: str
    text: str
    embed_text: str
    start_char: int
    end_char: int


def clean(markdown: str) -> tuple[str, str]:
    """Return (title, cleaned body): front matter, shortcodes and comments removed."""
    title = ""
    m = _FRONT.match(markdown)
    body = markdown
    if m:
        t = _TITLE.search(m.group(1))
        if t:
            title = t.group(1).strip().strip('"').strip("'")
        body = markdown[m.end() :]
    body = _HTML_COMMENT.sub("", body)
    body = _SHORTCODE_PAIR.sub("", body)
    body = _WS.sub(" ", body)
    body = _BLANKS.sub("\n\n", body)
    return title, body.strip() + "\n"


def _chunk_id(path: str, strategy: str, start: int, end: int) -> str:
    """A stable id from what the chunk is, not when it was made."""
    raw = f"{path}\x00{strategy}\x00{start}\x00{end}".encode()
    return hashlib.sha1(raw, usedforsecurity=False).hexdigest()[:16]


def _sections(body: str) -> Iterator[tuple[list[str], int, int]]:
    """Yield (heading stack, start, end) for each heading section of the cleaned body."""
    heads = list(_HEADING.finditer(body))
    stack: list[tuple[int, str]] = []
    if not heads or heads[0].start() > 0:
        end = heads[0].start() if heads else len(body)
        yield [], 0, end
    for i, h in enumerate(heads):
        level, text = len(h.group(1)), h.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        yield [t for _, t in stack], h.end(), end


_LIST_ITEM = re.compile(r"^(?:[-*+]|\d+[.)])\s", re.M)
_TABLE_ROW = re.compile(r"^\|.*\|\s*$", re.M)


def _blocks(span: str, max_chars: int) -> list[tuple[int, int, str]]:
    """Blocks of a span as (start, end, context): paragraphs, list items, or groups of table rows.

    A list is returned item by item. A table longer than `max_chars` is cut into row groups; each
    group after the first carries the header rows as `context`, so the embedded text still says
    what the columns mean while the cited text stays a verbatim slice of the page.
    """
    out: list[tuple[int, int, str]] = []
    for p in re.finditer(r"[^\n]+(?:\n[^\n]+)*", span):
        text = p.group(0)
        items = [m.start() for m in _LIST_ITEM.finditer(text)]
        rows = [m for m in _TABLE_ROW.finditer(text)]
        if len(items) >= 2 and items[0] == 0:
            bounds = items + [len(text)]
            out.extend(
                (p.start() + a, p.start() + b, "") for a, b in zip(bounds[:-1], bounds[1:], strict=True)
            )
        elif len(rows) >= 3 and rows[0].start() == 0 and len(text) > max_chars:
            header = text[rows[0].start() : rows[1].end()]
            group_start, context = rows[0].start(), ""
            for r in rows[2:]:
                if r.end() - group_start > max_chars and group_start < r.start():
                    out.append((p.start() + group_start, p.start() + r.start(), context))
                    group_start, context = r.start(), header
            out.append((p.start() + group_start, p.end(), context))
        else:
            out.append((p.start(), p.end(), ""))
    return out


def _split_long(body: str, start: int, end: int, max_chars: int) -> Iterator[tuple[int, int, str]]:
    """Split a span at paragraph, list-item and table-row breaks so no piece passes `max_chars`.

    Yields (start, end, context). A lone block longer than `max_chars` stays whole: cutting a
    sentence in half costs more than a long chunk does. The embedding model truncates at 512
    tokens, so such a chunk is only found by its head; the index command counts how many there are.
    """
    span = body[start:end]
    if len(span) <= max_chars:
        yield start, end, ""
        return
    cur_s = cur_e = None
    cur_ctx = ""
    for a, b, ctx in _blocks(span, max_chars):
        s, e = start + a, start + b
        if cur_s is None:
            cur_s, cur_e, cur_ctx = s, e, ctx
        elif e - cur_s <= max_chars and not ctx:
            cur_e = e
        else:
            yield cur_s, cur_e, cur_ctx
            cur_s, cur_e, cur_ctx = s, e, ctx
    if cur_s is not None:
        yield cur_s, cur_e, cur_ctx


def chunk_heading(path: str, markdown: str, *, embed_headings: bool, max_chars: int = 2000) -> list[Chunk]:
    """Heading-based chunks; `embed_headings` chooses `heading+` over `heading`."""
    strategy = "heading+" if embed_headings else "heading"
    title, body = clean(markdown)
    out: list[Chunk] = []
    for stack, s0, e0 in _sections(body):
        for s, e, ctx in _split_long(body, s0, e0, max_chars):
            text = body[s:e].strip()
            if len(text) < 40:
                continue
            heading_path = " > ".join([title, *stack]) if title else " > ".join(stack)
            embed_text = f"{ctx}\n{text}" if ctx else text
            if embed_headings and heading_path:
                embed_text = f"{heading_path}\n{embed_text}"
            out.append(
                Chunk(
                    _chunk_id(path, strategy, s, e),
                    strategy,
                    path,
                    title,
                    heading_path,
                    text,
                    embed_text,
                    s,
                    e,
                )
            )
    return out


def chunk_fixed(path: str, markdown: str, *, words: int = 250, overlap: int = 50) -> list[Chunk]:
    """Sliding word windows over the cleaned body, structure ignored."""
    title, body = clean(markdown)
    tokens = list(re.finditer(r"\S+", body))
    out: list[Chunk] = []
    step = max(1, words - overlap)
    for i in range(0, max(1, len(tokens)), step):
        window = tokens[i : i + words]
        if not window:
            break
        s, e = window[0].start(), window[-1].end()
        text = body[s:e]
        if len(text) < 40:
            continue
        out.append(Chunk(_chunk_id(path, "fixed", s, e), "fixed", path, title, title, text, text, s, e))
        if i + words >= len(tokens):
            break
    return out


def chunk_article(path: str, markdown: str) -> list[Chunk]:
    """The whole page as one chunk, title first: the unit a whole-document baseline retrieves."""
    title, body = clean(markdown)
    text = body.strip()
    if not text:
        return []
    embed_text = f"{title}\n{text}" if title else text
    return [
        Chunk(
            _chunk_id(path, "article", 0, len(body)),
            "article",
            path,
            title,
            title,
            text,
            embed_text,
            0,
            len(body),
        )
    ]


def chunk(path: str, markdown: str, strategy: str) -> list[Chunk]:
    """Dispatch on a strategy name from `STRATEGIES`."""
    if strategy == "article":
        return chunk_article(path, markdown)
    if strategy == "fixed":
        return chunk_fixed(path, markdown)
    if strategy == "heading":
        return chunk_heading(path, markdown, embed_headings=False)
    if strategy == "heading+":
        return chunk_heading(path, markdown, embed_headings=True)
    raise ValueError(f"unknown strategy {strategy!r}; one of {STRATEGIES}")
