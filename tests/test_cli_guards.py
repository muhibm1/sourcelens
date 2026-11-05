"""The command line's guards: the model commands stop before any call unless --yes is passed."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the CLI as a subprocess from the repo root, with no API key in the environment."""
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "HOME": "/tmp"}
    return subprocess.run(
        [sys.executable, "-m", "marginalia.cli", *args],
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
        timeout=120,
    )


def test_eval_answers_prints_the_estimate_and_stops_without_yes():
    """Exit 1, a plan line with a dollar figure, no report written, no database needed."""
    r = _run("eval-answers", "--gold", "gold/dev2.jsonl")
    assert r.returncode == 1, r.stderr
    assert "plan: 51 questions, 102 model calls on claude-haiku-5-5" in r.stdout
    assert "estimated $" in r.stdout
    assert "pass --yes" in r.stderr


def test_answer_without_rewrite_plans_one_call():
    """The single-question command counts one call when rewriting is off."""
    r = _run("answer", "--no-rewrite", "how much notice for time off?")
    assert r.returncode == 1
    assert "1 questions, 1 model calls" in r.stdout


def test_heldout_answers_need_a_frozen_version():
    """The held-out split is refused by the model step too, before the estimate."""
    r = _run("eval-answers", "--gold", "gold/heldout.jsonl", "--yes", "--replay-only")
    assert r.returncode == 1
    assert "frozen" in r.stderr
    assert "plan:" not in r.stdout
