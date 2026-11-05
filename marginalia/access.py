"""Who may read which pages: a policy over handbook sections, enforced before ranking, not after.

The GitLab Handbook is public, so any permission model over it is simulated, and this one says so.
It exists to measure the property every enterprise deployment is asked for first: a passage the
asker may not read never appears at any stage of retrieval, not in a keyword arm, not in the dense
arm, not in the fused list the reranker sees. Filtering after ranking would leak through the
ranks (a forbidden passage that took rank 1 pushes everything down) and through the count (an
empty page of results says the answer exists). So every arm takes the allowed set as an input.

A policy maps a handbook section (the path segment after `content/handbook/`) to the groups
that may read it. Every asker is in `everyone`. The default policy below is a plausible company,
not GitLab's real one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

EVERYONE = "everyone"
PREFIX = "content/handbook/"

# section -> groups that may read it. A section not listed is readable by everyone.
DEFAULT_RULES: dict[str, tuple[str, ...]] = {
    "finance": ("finance", "managers"),
    "total-rewards": ("people", "managers"),
    "people-group": ("people",),
    "leadership": ("managers",),
    "legal": ("legal",),
    "hiring": ("people", "managers"),
}


@dataclass(frozen=True)
class Policy:
    """Sections and the groups that may read them."""

    rules: dict[str, tuple[str, ...]]

    @classmethod
    def default(cls) -> Policy:
        """The simulated company."""
        return cls(dict(DEFAULT_RULES))

    @classmethod
    def load(cls, path: Path) -> Policy:
        """A JSON object of section -> list of groups."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls({s: tuple(g) for s, g in raw.items()})

    @property
    def groups(self) -> tuple[str, ...]:
        """Every group the policy names, plus everyone."""
        seen = {EVERYONE}
        for gs in self.rules.values():
            seen.update(gs)
        return tuple(sorted(seen))

    def readers_of(self, section: str) -> tuple[str, ...]:
        """Groups that may read a section; everyone for an unlisted one."""
        return self.rules.get(section, (EVERYONE,))

    def can_read(self, groups: frozenset[str], section: str) -> bool:
        """Whether an asker with these groups may read a section."""
        readers = self.readers_of(section)
        return EVERYONE in readers or bool(groups & set(readers))

    def readable_sections(self, groups: frozenset[str], sections: tuple[str, ...]) -> tuple[str, ...]:
        """The sections an asker may read, from the sections indexed."""
        return tuple(s for s in sections if self.can_read(groups, s))

    def readers_of_path(self, path: str) -> tuple[str, ...]:
        """Groups that may read a page by its path."""
        return self.readers_of(section_of(path))


def section_of(path: str) -> str:
    """The handbook section a page path belongs to."""
    rest = path.removeprefix(PREFIX)
    return rest.split("/", 1)[0]


def prefixes(sections: tuple[str, ...]) -> list[str]:
    """SQL LIKE patterns for the pages of these sections."""
    return [f"{PREFIX}{s}/%" for s in sections]


def parse_groups(text: str | None) -> frozenset[str] | None:
    """`--as finance,managers` to a group set; None means no filtering at all."""
    if text is None:
        return None
    return frozenset(g.strip() for g in text.split(",") if g.strip()) | {EVERYONE}
