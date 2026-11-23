"""Fetch the corpus at a pinned commit, with the provenance every chunk will carry.

The corpus is the GitLab Handbook (https://gitlab.com/gitlab-com/content-sites/handbook), the
public internal handbook of a real company, published under CC BY-SA 4.0. Only the sections in
`SECTIONS` are fetched: the people, finance and company-policy parts, where questions have a
single right answer and the answer changes over time. A sparse, blob-less checkout keeps the
download to the files that are indexed.

Every function here takes argument arrays to git, never a shell string, and nothing is fetched
that the manifest does not name.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

REMOTE = "https://gitlab.com/gitlab-com/content-sites/handbook.git"
LICENCE = "CC BY-SA 4.0"
ROOT = "content/handbook"
SECTIONS = (
    "about",
    "communication",
    "company",
    "finance",
    "hiring",
    "leadership",
    "legal",
    "people-group",
    "people-policies",
    "total-rewards",
    "tools-and-tips",
)


@dataclass(frozen=True)
class Manifest:
    """What was fetched, so an index can say exactly which corpus it measured."""

    remote: str
    commit: str
    committed_at: str
    fetched_at: str
    sections: tuple[str, ...]
    files: int
    licence: str = LICENCE
    root: str = ROOT

    def write(self, path: Path) -> None:
        """Save the manifest as JSON next to the checkout."""
        path.write_text(json.dumps(asdict(self), indent=2) + "\n")

    @classmethod
    def read(cls, path: Path) -> Manifest:
        """Load a manifest written by `write`."""
        data = json.loads(path.read_text())
        data["sections"] = tuple(data["sections"])
        return cls(**data)


def _git(args: list[str], cwd: Path) -> str:
    """Run one git command in `cwd` and return its stdout."""
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def fetch(commit: str, dest: Path, sections: tuple[str, ...] = SECTIONS) -> Manifest:
    """Check out `sections` of the handbook at `commit` into `dest` and write `manifest.json`."""
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        _git(["init", "-q"], dest)
        _git(["remote", "add", "origin", REMOTE], dest)
        _git(["config", "gc.auto", "0"], dest)
    _git(["sparse-checkout", "init", "--cone"], dest)
    _git(["sparse-checkout", "set", *(f"{ROOT}/{s}" for s in sections)], dest)
    _git(["fetch", "--depth", "1", "--filter=blob:none", "origin", commit], dest)
    _git(["checkout", "-q", "--detach", commit], dest)
    committed_at = _git(["log", "-1", "--format=%cI", commit], dest)
    files = len(markdown_files(dest, sections))
    manifest = Manifest(
        remote=REMOTE,
        commit=commit,
        committed_at=committed_at,
        fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
        sections=tuple(sections),
        files=files,
    )
    manifest.write(dest / "manifest.json")
    return manifest


def markdown_files(dest: Path, sections: tuple[str, ...] = SECTIONS, root: str = ROOT) -> list[Path]:
    """Every Markdown file of the fetched sections, sorted so runs are reproducible."""
    found: list[Path] = []
    for section in sections:
        base = dest / root / section
        if base.exists():
            found.extend(p for p in base.rglob("*.md") if p.is_file())
    return sorted(found)


def relative_path(dest: Path, file: Path) -> str:
    """The path of a file as the handbook repository names it (the id every chunk cites)."""
    return file.relative_to(dest).as_posix()
