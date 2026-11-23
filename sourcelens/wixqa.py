"""A second corpus and an outside answer key: WixQA (Wix AI Research, arXiv 2505.08643, MIT).

WixQA is a public benchmark for retrieval-augmented answering in customer support. It has a
snapshot of the Wix Help Center (6,221 articles, 2024-12-02) and three question sets. The one that
matters here is ExpertWritten: 200 real support tickets, each answered by Wix support experts,
reviewed by three peers, and tagged with the articles the answer needs. Nobody connected to
SourceLens wrote a question, an answer or a label.

This module only prepares that data for the existing pipeline:

- `build_corpus` turns each article's HTML into Markdown with its headings, lists and tables, one
  file per article, so the same chunkers run unchanged. `articles.json` maps every file back to
  the benchmark's article id, which is what the answer key names.
- `load_questions` reads a question set and gives each question a stable id.
- `EXPAND_SYSTEM`, `JUDGE_SYSTEM` and `ANSWER_SYSTEM` are the handbook prompts reworded for a help
  center. They say what the corpus is; they never see an answer key.

The data is pinned by the dataset revision and by the sha256 of each file.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path

from .corpus import Manifest

DATASET = "https://huggingface.co/datasets/Wix/WixQA"
REVISION = "d662dc42479c14e202eccd832f8c4b66a035c4cc"
SNAPSHOT = "2024-12-02T00:00:00+00:00"
LICENCE = "MIT"
ROOT = "content/wix"
SECTION = "article"
FILES = {
    "wix_kb_corpus/wix_kb_corpus.jsonl": "46b852c60b85fb1828e7c6118bb56ba796eba99120a6b69c6b984c06e1c5e1fe",
    "wixqa_expertwritten/test.jsonl": "a1bb6888a8394f980bc88f0d09b873fcd283ff4c9782600bc203f8103c2f1bad",
    "wixqa_simulated/test.jsonl": "9a2b9f42c081467b3de5bd92511e770bca3cc7977f169526fd78dd3c985ac4a8",
    "wixqa_synthetic/test.jsonl": "1d7e79f328db46537934081b3d9814b02dd0098d67a072cac5dadac636432054",
}
REFUSAL = "Not in the help center."

EXPAND_SYSTEM = (
    "You help search a company's help center (the Wix Help Center: articles on building and "
    "running a website with Wix, its editors, domains, billing and plans, online stores, "
    "bookings, events, payments, email and marketing, plus known issues and feature requests). A "
    "customer asked the question below in their own words. The help center may use different "
    "words for the same thing. Write what a search needs to find the article that answers it.\n"
    "Reply with JSON only, in this shape:\n"
    '{"queries": ["...", "...", "..."], "passage": "..."}\n'
    "queries: three short searches (4 to 12 words each), each naming the topic the way a "
    "help article or heading would, using different likely terms. passage: two or three "
    "sentences written as the help center itself would state the answer, with the product terms "
    "an article would use. Do not answer from knowledge of Wix; guessing the wording is enough."
)

JUDGE_SYSTEM = (
    "You rank help center passages for a customer's question. Each passage is numbered and shows "
    "its article and heading. Pick the passages that state what the question asks: the specific "
    "steps, setting, limit or answer, for the product and situation the question is about. A "
    "passage that is only on the same topic ranks below one that gives the answer. If the "
    "question has two parts, include the best passage for each part. Reply with JSON only: "
    '{"ranked": [n, n, ...]}, the passage numbers best first, at most 10, and an empty list if '
    "none of them answers it."
)

ANSWER_SYSTEM = (
    "You answer questions from Wix customers using only the numbered help center passages "
    "given, the way a support agent would. Use the passages for the product and situation the "
    "customer asks about; steps for a different product or editor do not count. Reply with JSON "
    'only, no other text: {"claims": [{"text": "...", "passage": 1, "quote": "..."}]}. Each '
    "claim is one sentence or one step of the answer, `passage` is the number of the one passage "
    "that states it, and `quote` is the shortest run of words, copied exactly from that passage, "
    "that states the claim (at most 200 characters). Give the full answer in order, in at most "
    "eight claims. When the passages say something is not possible, or answer only part of the "
    'question, say what they do state. Reply {"claims": []} only when no passage bears on what '
    "was asked. Never use knowledge from outside the passages."
)

BASELINE_SYSTEM = (
    "Answer the customer's question based on the given help center documents. Give the full "
    "answer a support agent would give. Only give me the answer and do not output any other words."
)

_SLUG = re.compile(r"[^a-z0-9-]+")
_SPACE = re.compile(r"[ \t ]+")
_BLOCK = {"div", "p", "ul", "ol", "table", "thead", "tbody", "figure", "figcaption", "pre", "hr"}


class _Markdown(HTMLParser):
    """Help-center HTML to Markdown: headings, lists, tables and text; images and scripts dropped."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.lists: list[list] = []
        self.cells: list[str] | None = None
        self.rows = 0
        self.skip = 0
        self.title_class = False

    def _text(self, s: str) -> None:
        """Append text to the open table cell, or to the page."""
        if self.cells is not None:
            self.cells[-1] += s
        else:
            self.out.append(s)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Open a block: a heading at its stated level, a list item, a table row or cell."""
        a = dict(attrs)
        if tag in ("script", "style", "svg", "iframe"):
            self.skip += 1
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            cls = a.get("class") or ""
            level = a.get("level") or ""
            depth = int(level) - 1 if level.isdigit() else (4 if "title" in cls else int(tag[1]))
            self.out.append("\n\n" + "#" * max(2, min(depth, 6)) + " ")
        elif tag in ("ul", "ol"):
            self.lists.append([tag, 0])
            self.out.append("\n\n")
        elif tag == "li":
            kind = self.lists[-1] if self.lists else ["ul", 0]
            kind[1] += 1
            mark = f"{kind[1]}." if kind[0] == "ol" else "-"
            self._text("\n" + mark + " ")
        elif tag == "tr":
            self.cells = []
        elif tag in ("td", "th"):
            if self.cells is not None:
                self.cells.append("")
        elif tag == "br":
            self._text(" ")
        elif tag == "div" and "info-title" in (a.get("class") or ""):
            self.title_class = True
            self.out.append("\n\n**")
        elif tag in _BLOCK and self.cells is None and not self.lists:
            self.out.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        """Close a block; a finished table row becomes one pipe row, with a rule after the first."""
        if tag in ("script", "style", "svg", "iframe"):
            self.skip = max(0, self.skip - 1)
        elif tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.out.append("\n\n")
        elif tag in ("ul", "ol"):
            if self.lists:
                self.lists.pop()
            self.out.append("\n\n")
        elif tag == "tr" and self.cells is not None:
            cells = [" ".join(c.split()).replace("|", "/") for c in self.cells]
            self.cells = None
            self.rows += 1
            self.out.append("\n| " + " | ".join(cells) + " |")
            if self.rows == 1:
                self.out.append("\n|" + " --- |" * len(cells))
        elif tag == "table":
            self.rows = 0
            self.out.append("\n\n")
        elif tag == "div" and self.title_class:
            self.title_class = False
            self.out.append("**\n\n")
        elif tag in _BLOCK and self.cells is None and not self.lists:
            self.out.append("\n\n")

    def handle_data(self, data: str) -> None:
        """Keep text outside scripts; newlines inside a block are spaces."""
        if not self.skip:
            self._text(data.replace("\n", " "))


def to_markdown(html: str) -> str:
    """The article body as Markdown; whitespace collapsed, blank lines kept between blocks."""
    p = _Markdown()
    p.feed(html or "")
    p.close()
    lines = [_SPACE.sub(" ", ln).strip() for ln in "".join(p.out).split("\n")]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
    text = re.sub(r"^(#{2,6})\s*$", "", text, flags=re.M)
    return text.strip() + "\n"


def slug(url: str) -> str:
    """The article's own name in its URL, safe as a file name."""
    return _SLUG.sub("-", url.rstrip("/").rsplit("/", 1)[-1].lower()).strip("-")[:150]


def sha256(path: Path) -> str:
    """The sha256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pins(source: Path) -> list[str]:
    """Which downloaded files are missing or differ from the pinned revision."""
    bad = []
    for name, want in FILES.items():
        f = source / name
        if not f.exists():
            bad.append(f"{name}: missing")
        elif sha256(f) != want:
            bad.append(f"{name}: sha256 differs from the pinned revision")
    return bad


def build_corpus(source: Path, dest: Path) -> Manifest:
    """Write one Markdown file per article under `dest`, with `manifest.json` and `articles.json`."""
    base = dest / ROOT / SECTION
    base.mkdir(parents=True, exist_ok=True)
    articles: dict[str, dict[str, str]] = {}
    seen: set[str] = set()
    with (source / "wix_kb_corpus/wix_kb_corpus.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            name = slug(row["url"])
            if name in seen:
                name = f"{name}-{row['id'][:8]}"
            seen.add(name)
            title = " ".join((row.get("title") or "").split()).replace('"', "'")
            body = to_markdown(row.get("html_content") or "") if row.get("html_content") else ""
            if len(body.strip()) < 40:
                body = (row.get("contents") or "").strip() + "\n"
            (base / f"{name}.md").write_text(f'---\ntitle: "{title}"\n---\n\n{body}', encoding="utf-8")
            articles[f"{ROOT}/{SECTION}/{name}.md"] = {
                "id": row["id"],
                "url": row["url"],
                "type": row.get("article_type", ""),
            }
    (dest / "articles.json").write_text(json.dumps(articles, indent=0, sort_keys=True) + "\n")
    manifest = Manifest(
        remote=DATASET,
        commit=REVISION,
        committed_at=SNAPSHOT,
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
        sections=(SECTION,),
        files=len(articles),
        licence=LICENCE,
        root=ROOT,
    )
    manifest.write(dest / "manifest.json")
    return manifest


@dataclass(frozen=True)
class Question:
    """One benchmark question with the answer and the articles its authors say it needs."""

    id: str
    question: str
    answer: str
    article_ids: tuple[str, ...]


def load_questions(path: Path, prefix: str) -> list[Question]:
    """Read a question set; ids are the prefix and the line number, so they never move."""
    out = []
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if line.strip():
                row = json.loads(line)
                out.append(
                    Question(f"{prefix}-{i:04d}", row["question"], row["answer"], tuple(row["article_ids"]))
                )
    return out


def article_index(corpus: Path) -> dict[str, str]:
    """File path to benchmark article id, as `build_corpus` wrote it."""
    data = json.loads((corpus / "articles.json").read_text())
    return {path: meta["id"] for path, meta in data.items()}
