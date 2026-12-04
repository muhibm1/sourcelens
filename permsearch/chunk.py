"""Cut a document into passages of about 1,200 characters, keeping each passage inside one section.

Tickets, issues, CRM records and meeting notes carry sections as `name:` lines (`description:`,
`comments:`); wiki pages carry Markdown headings. Each passage remembers its section, so a
support ticket's staff-only sections can be marked internal.
"""

from __future__ import annotations

import re

KEY_LINE = re.compile(r"^([a-z][a-z_ ]{1,40}):\s*$")
HEADING = re.compile(r"^#{1,4}\s+(.{1,120})$")
TARGET = 1200
HARD_MAX = 2000


def sections(content: str) -> list[tuple[str, str]]:
    """Split content into (section name, text) pairs in order. Text before any marker is ''."""
    content = content.replace("\r\n", "\n")
    if "\n" not in content and "\\n" in content:
        content = content.replace("\\n", "\n")
    out: list[tuple[str, list[str]]] = [("", [])]
    for line in content.split("\n"):
        m = KEY_LINE.match(line)
        h = None if m else HEADING.match(line)
        if m:
            out.append((m.group(1).strip(), []))
        elif h:
            out.append((h.group(1).strip(), [line]))
        else:
            out[-1][1].append(line)
    return [(name, "\n".join(lines).strip()) for name, lines in out if "\n".join(lines).strip()]


def pieces(text: str) -> list[str]:
    """Pack paragraphs into pieces near TARGET characters; split any very long paragraph."""
    paras: list[str] = []
    for p in re.split(r"\n\s*\n", text):
        p = p.strip()
        while len(p) > HARD_MAX:
            cut = p.rfind(" ", TARGET, HARD_MAX)
            cut = cut if cut > 0 else TARGET
            paras.append(p[:cut])
            p = p[cut:].strip()
        if p:
            paras.append(p)
    out: list[str] = []
    cur = ""
    for p in paras:
        if cur and len(cur) + len(p) + 2 > TARGET:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def chunk(content: str) -> list[tuple[str, str]]:
    """Every (section, passage text) pair for one document, in reading order."""
    return [(name, piece) for name, text in sections(content) for piece in pieces(text)]
