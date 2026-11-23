"""Pack queued prompts into batches, and record the replies once they are written.

`eval-wixqa` queues every model prompt it has no recorded reply for as `pending/<model>/<key>.txt`.

    python scripts/batch_replies.py pack   --pending pending --model claude-sonnet-5-5 --out batches
    python scripts/batch_replies.py record --pending pending --model claude-sonnet-5-5 \
        --replies replies --replay replay/wixqa

`pack` writes `batches/<model>-NNN.txt`, each a list of prompt files whose total size stays under
`--chars`. Whatever answers a batch writes the reply to each prompt as `replies/<key>.txt`.
`record` appends those replies to the replay file and removes the prompts from the queue.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from sourcelens.answer import BatchProvider


def pack(pending: Path, model: str, out: Path, chars: int, most: int) -> int:
    """Write batch lists of prompt files; returns how many batches."""
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob(f"{model}-*.txt"):
        old.unlink()
    files = sorted((pending / model).glob("*.txt"))
    batches: list[list[Path]] = [[]]
    size = 0
    for f in files:
        n = f.stat().st_size
        if batches[-1] and (size + n > chars or len(batches[-1]) >= most):
            batches.append([])
            size = 0
        batches[-1].append(f)
        size += n
    batches = [b for b in batches if b]
    for i, b in enumerate(batches, start=1):
        (out / f"{model}-{i:03d}.txt").write_text("\n".join(str(f.resolve()) for f in b) + "\n")
    print(f"{len(files)} prompts in {len(batches)} batches under {out}")
    return len(batches)


def record(pending: Path, model: str, replies: Path, replay: Path) -> int:
    """Record every reply that has a queued prompt; returns how many prompts are still queued."""
    provider = BatchProvider(replay / f"{model}.jsonl", pending / model, model)
    done = refused = 0
    for f in sorted((pending / model).glob("*.txt")):
        reply = replies / f"{f.stem}.txt"
        if reply.exists() and reply.read_text(encoding="utf-8").strip():
            body = provider.check_reply(f.stem, reply.read_text(encoding="utf-8"))
            if body is None:
                refused += 1
                reply.rename(reply.with_suffix(".refused"))
                continue
            provider.record(f.stem, body)
            done += 1
    left = len(list((pending / model).glob("*.txt")))
    print(f"recorded {done}, refused {refused} (wrong id or echo), still queued {left}")
    return left


def main() -> int:
    """Parse the command line and run one of the two steps."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["pack", "record"])
    p.add_argument("--pending", type=Path, default=Path("pending"))
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=Path("batches"))
    p.add_argument("--replies", type=Path, default=Path("replies"))
    p.add_argument("--replay", type=Path, default=Path("replay/wixqa"))
    p.add_argument("--chars", type=int, default=160_000)
    p.add_argument("--most", type=int, default=25)
    args = p.parse_args()
    if args.step == "pack":
        pack(args.pending, args.model, args.out, args.chars, args.most)
        return 0
    return 0 if record(args.pending, args.model, args.replies, args.replay) == 0 else 3


if __name__ == "__main__":
    raise SystemExit(main())
