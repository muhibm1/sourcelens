"""What changed in the corpus between two commits, and what that does to the gold set and the index.

A handbook changes every week. Freshness is the question of whether the index and the question
set still describe the pages people read today. This compares two checkouts: pages added,
removed and edited; gold answers whose quote no longer appears (the answer moved or the policy
changed); and how many chunk texts are new per strategy, which is exactly the number of
embeddings a re-index has to compute because the vector cache is keyed by text.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import corpus
from .chunking import STRATEGIES, chunk, clean
from .eval import gold as gold_mod


@dataclass
class Freshness:
    """The comparison of an old checkout against a new one."""

    old_commit: str
    new_commit: str
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unchanged: int = 0
    new_chunk_texts: dict[str, int] = field(default_factory=dict)
    total_chunks: dict[str, int] = field(default_factory=dict)
    gold_broken: dict[str, list[str]] = field(default_factory=dict)
    gold_on_changed_pages: dict[str, list[str]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        """Plain data for JSON."""
        return asdict(self)


def _texts(root: Path, sections: tuple[str, ...]) -> dict[str, str]:
    """Relative path to cleaned body for every Markdown file of a checkout."""
    return {
        corpus.relative_path(root, f): clean(f.read_text())[1] for f in corpus.markdown_files(root, sections)
    }


def _h(s: str) -> str:
    return hashlib.sha1(s.encode(), usedforsecurity=False).hexdigest()


def compare(old_root: Path, new_root: Path, gold_files: list[Path] | None = None) -> Freshness:
    """Compare two checkouts that each hold a `manifest.json`."""
    old_m = corpus.Manifest.read(old_root / "manifest.json")
    new_m = corpus.Manifest.read(new_root / "manifest.json")
    old, new = _texts(old_root, old_m.sections), _texts(new_root, new_m.sections)
    fr = Freshness(old_m.commit, new_m.commit)
    fr.added = sorted(set(new) - set(old))
    fr.removed = sorted(set(old) - set(new))
    fr.changed = sorted(p for p in set(old) & set(new) if _h(old[p]) != _h(new[p]))
    fr.unchanged = len(set(old) & set(new)) - len(fr.changed)
    for strategy in STRATEGIES:
        old_keys = {
            _h(c.embed_text) for p, _ in old.items() for c in chunk(p, (old_root / p).read_text(), strategy)
        }
        new_chunks = [c for p in new for c in chunk(p, (new_root / p).read_text(), strategy)]
        fr.total_chunks[strategy] = len(new_chunks)
        fr.new_chunk_texts[strategy] = sum(1 for c in new_chunks if _h(c.embed_text) not in old_keys)
    for gf in gold_files or []:
        items = gold_mod.load(gf)
        broken = gold_mod.check_anchors(items, new_root)
        fr.gold_broken[gf.name] = sorted({b.split(":")[0] for b in broken})
        touched = set(fr.changed) | set(fr.removed)
        fr.gold_on_changed_pages[gf.name] = sorted(
            {i.id for i in items for a in i.answers if a.path in touched}
        )
    return fr


def render(fr: Freshness) -> str:
    """A short plain-text summary."""
    lines = [
        f"{fr.old_commit[:12]} -> {fr.new_commit[:12]}: {len(fr.added)} pages added, "
        f"{len(fr.removed)} removed, {len(fr.changed)} edited, {fr.unchanged} unchanged",
    ]
    for s in STRATEGIES:
        lines.append(
            f"  {s}: {fr.new_chunk_texts[s]} of {fr.total_chunks[s]} chunk texts are new (that many to embed)"
        )
    for name, broken in fr.gold_broken.items():
        on = fr.gold_on_changed_pages.get(name, [])
        lines.append(
            f"  {name}: {len(on)} questions sit on edited or removed pages, "
            f"{len(broken)} answers no longer quote their page"
            + (f" ({', '.join(broken)})" if broken else "")
        )
    return "\n".join(lines)
