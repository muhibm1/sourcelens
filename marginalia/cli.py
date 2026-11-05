"""The command line: fetch the corpus, index it, search it, evaluate it.

    marginalia fetch  --commit <sha>                 # pinned handbook sections into corpus/handbook
    marginalia index  --strategy heading+            # chunk, store in Postgres, embed into index/
    marginalia search --strategy heading+ "question" # ranked hits with every stage's rank
    marginalia eval   --gold gold/dev.jsonl          # per-stage recall, coverage, MRR; JSON report
    marginalia check-gold --gold gold/dev.jsonl      # every anchor still quotes its file
    marginalia freshness --commit <newer sha>        # what a newer handbook does to pages, chunks and gold

Exit codes: 0 ran to completion (an evaluation that ran is 0 whatever the numbers say), 1 for a
broken input (missing corpus, unsound gold set, unreachable database), 2 for a usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import corpus, freshness, store
from .chunking import STRATEGIES, chunk
from .embed import EMBED_MODEL, RERANK_MODEL, Embedder, Reranker
from .eval import gold as gold_mod
from .eval import metrics
from .retrieve import STAGES, Retriever
from .vectors import VectorCache, VectorIndex

CORPUS = Path("corpus/handbook")
INDEX = Path("index")
REPORTS = Path("reports")


def _fail(msg: str) -> int:
    """Print a FAIL line and return exit code 1."""
    print(f"FAIL: {msg}", file=sys.stderr)
    return 1


def cmd_fetch(args: argparse.Namespace) -> int:
    """Fetch the pinned corpus."""
    m = corpus.fetch(args.commit, args.corpus)
    print(f"fetched {m.files} files at {m.commit[:12]} ({m.committed_at}) into {args.corpus}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    """Chunk every page with one strategy, store the chunks, embed them."""
    manifest_path = args.corpus / "manifest.json"
    if not manifest_path.exists():
        return _fail(f"no corpus at {args.corpus}; run `marginalia fetch` first")
    manifest = corpus.Manifest.read(manifest_path)
    t0 = time.perf_counter()
    chunks = []
    for f in corpus.markdown_files(args.corpus, manifest.sections):
        chunks.extend(chunk(corpus.relative_path(args.corpus, f), f.read_text(), args.strategy))
    t_chunk = time.perf_counter() - t0
    try:
        with store.connect(args.database_url) as con:
            store.ensure_schema(con)
            store.record_run(con, manifest)
            n = store.replace_chunks(con, args.strategy, manifest.commit, chunks)
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    t1 = time.perf_counter()
    emb = Embedder(args.embed_model)
    cache = VectorCache.load(args.index, emb.model)
    new = cache.missing([c.embed_text for c in chunks])
    if new:
        cache.add(new, emb.passages(new))
        cache.save(args.index)
    matrix = cache.matrix_for([c.embed_text for c in chunks])
    VectorIndex([c.chunk_id for c in chunks], matrix, emb.model).save(args.index, args.strategy)
    t_embed = time.perf_counter() - t1
    long = sum(1 for c in chunks if len(c.text) > 2000)
    print(
        f"{args.strategy}: {n} chunks from {manifest.files} files ({long} over 2,000 chars); "
        f"chunking {t_chunk:.1f}s, embedding {len(new)} new texts in {t_embed:.1f}s"
    )
    return 0


def _retriever(args: argparse.Namespace, con, rerank: bool) -> Retriever:
    """Build a retriever for the strategy, with a reranker when asked."""
    return Retriever(con, args.strategy, args.index, reranker=Reranker(args.rerank_model) if rerank else None)


def cmd_search(args: argparse.Namespace) -> int:
    """Print the top hits for one question."""
    try:
        with store.connect(args.database_url) as con:
            r = _retriever(args, con, not args.no_rerank)
            t0 = time.perf_counter()
            hits = r.search(args.question, k=args.k)
            ms = (time.perf_counter() - t0) * 1000
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    if args.json:
        print(
            json.dumps(
                {"question": args.question, "elapsed_ms": round(ms, 1), "hits": [h.as_dict() for h in hits]},
                indent=2,
            )
        )
        return 0
    print(f"{len(hits)} hits in {ms:.0f} ms")
    for h in hits:
        ranks = " ".join(f"{s[:2]}={v if v is not None else '-'}" for s, v in h.ranks.items())
        print(f"\n[{h.chunk_id}] {h.row.get('path')}\n  {h.row.get('heading_path')}  ({ranks})")
        print("  " + " ".join(h.row.get("text", "").split())[:300])
    return 0


def cmd_check_gold(args: argparse.Namespace) -> int:
    """Validate the gold file and confirm every anchor quotes its file at this commit."""
    try:
        items = gold_mod.load(args.gold)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        return _fail(f"{args.gold}: {e}")
    problems = gold_mod.check_anchors(items, args.corpus)
    kinds = {k: sum(1 for i in items if i.kind == k) for k in gold_mod.KINDS}
    print(f"{len(items)} questions {kinds}; sha256 {gold_mod.sha256(args.gold)[:16]}")
    for p in problems:
        print("  " + p)
    return 1 if problems else 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Score every stage against the gold set and write a JSON report."""
    if "heldout" in args.gold.name:
        pin = args.gold.with_suffix(".sha256")
        if not args.frozen:
            return _fail("the held-out split is scored only for a frozen version; pass --frozen <version>")
        if not pin.exists() or pin.read_text().split()[0] != gold_mod.sha256(args.gold):
            return _fail(f"{args.gold} does not match its pin {pin}")
    try:
        items = gold_mod.load(args.gold)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        return _fail(f"{args.gold}: {e}")
    if problems := gold_mod.check_anchors(items, args.corpus):
        return _fail(f"gold set unsound ({len(problems)} anchors); run check-gold")
    strategies = [args.strategy] if args.strategy else list(STRATEGIES)
    report: dict = {
        "gold": str(args.gold),
        "gold_sha256": gold_mod.sha256(args.gold),
        "arm_k": args.arm_k,
        "rerank_k": args.rerank_k,
        "frozen": args.frozen,
        "arms": args.arms,
        "index": str(args.index),
        "strategies": {},
    }
    try:
        with store.connect(args.database_url) as con:
            reranker = None if args.no_rerank else Reranker(args.rerank_model)
            for strategy in strategies:
                if store.count(con, strategy) == 0:
                    print(f"skip {strategy}: not indexed")
                    continue
                r = Retriever(
                    con,
                    strategy,
                    args.index,
                    reranker=reranker,
                    rerank_chars=args.rerank_chars,
                    arms=args.arms,
                )
                results, lat = [], []
                stage_ms: dict[str, list[float]] = {}
                for item in items:
                    t0 = time.perf_counter()
                    st = r.stages(item.question, arm_k=args.arm_k, rerank_k=args.rerank_k)
                    lat.append((time.perf_counter() - t0) * 1000)
                    for name, ms in r.timings.items():
                        stage_ms.setdefault(name, []).append(ms)
                    ids = {cid for ids in st.values() for cid in ids}
                    rows = store.fetch_chunks(con, list(ids))
                    results.append(metrics.score_question(item, st, rows.__getitem__))
                stages = tuple(s for s in STAGES if s in results[0].gold_ranks) if results else STAGES
                summary = metrics.summarise(results, stages)
                summary["by_kind@5"] = {s: metrics.by_kind(results, s) for s in stages}
                lat.sort()
                summary["latency_ms"] = {
                    "p50": round(lat[len(lat) // 2], 1),
                    "p95": round(lat[int(len(lat) * 0.95) - 1], 1),
                    "max": round(lat[-1], 1),
                    "by_stage_p50": {n: round(sorted(v)[len(v) // 2], 1) for n, v in stage_ms.items()},
                }
                summary["rerank"] = {
                    "model": reranker.model if reranker else None,
                    "k": args.rerank_k,
                    "chars": args.rerank_chars,
                }
                summary["per_question"] = {
                    res.item.id: {s: res.first(s) for s in stages}
                    for res in results
                    if res.item.kind != "trap"
                }
                report["strategies"][strategy] = summary
                _print_summary(strategy, summary, stages)
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"{args.gold.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nreport: {out}")
    return 0


def cmd_freshness(args: argparse.Namespace) -> int:
    """Fetch a newer commit beside the indexed corpus and report what moved."""
    new_root = args.corpus.parent / f"{args.corpus.name}@{args.commit[:12]}"
    if not (new_root / "manifest.json").exists():
        old_m = corpus.Manifest.read(args.corpus / "manifest.json")
        corpus.fetch(args.commit, new_root, old_m.sections)
    gold_files = [p for p in (Path("gold/dev.jsonl"), Path("gold/heldout.jsonl")) if p.exists()]
    fr = freshness.compare(args.corpus, new_root, gold_files)
    print(freshness.render(fr))
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"freshness-{fr.old_commit[:12]}-{fr.new_commit[:12]}.json"
    out.write_text(json.dumps(fr.as_dict(), indent=2))
    print(f"report: {out}")
    return 0


def _print_summary(strategy: str, s: dict, stages: tuple[str, ...]) -> None:
    """One table per strategy: stage rows, recall@k columns."""
    by = " ".join(f"{n}={v}" for n, v in s["latency_ms"]["by_stage_p50"].items())
    print(
        f"\n{strategy}: {s['questions']} scored questions, {s['traps']} traps; "
        f"latency p50 {s['latency_ms']['p50']} ms, p95 {s['latency_ms']['p95']} ms (p50 by stage, ms: {by})"
    )
    print(
        f"{'stage':<10}"
        + "".join(f"{'r@' + str(k):>8}" for k in metrics.KS)
        + f"{'cov@5':>8}{'mrr@10':>8}{'missed':>8}"
    )
    for st in stages:
        row = s["stages"][st]
        print(
            f"{st:<10}"
            + "".join(f"{row[f'recall@{k}']:>8.3f}" for k in metrics.KS)
            + f"{row['coverage@5']:>8.3f}{row['mrr@10']:>8.3f}{len(row['missed']):>8}"
        )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch."""
    p = argparse.ArgumentParser(
        prog="marginalia", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--index", type=Path, default=INDEX)
    p.add_argument("--database-url", default=None, help="defaults to MARGINALIA_DATABASE_URL")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="fetch the pinned corpus")
    f.add_argument("--commit", required=True)
    f.set_defaults(fn=cmd_fetch)

    i = sub.add_parser("index", help="chunk, store and embed one strategy")
    i.add_argument("--strategy", choices=STRATEGIES, required=True)
    i.add_argument(
        "--embed-model", default=EMBED_MODEL, help="a fastembed model; use a separate --index per model"
    )
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", help="search one strategy")
    s.add_argument("question")
    s.add_argument("--strategy", choices=STRATEGIES, default="heading+")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--rerank-model", default=RERANK_MODEL)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_search)

    g = sub.add_parser("check-gold", help="validate a gold file against the corpus")
    g.add_argument("--gold", type=Path, default=Path("gold/dev.jsonl"))
    g.set_defaults(fn=cmd_check_gold)

    e = sub.add_parser("eval", help="score retrieval per stage")
    e.add_argument("--gold", type=Path, default=Path("gold/dev.jsonl"))
    e.add_argument("--strategy", choices=STRATEGIES, default=None, help="default: every indexed strategy")
    e.add_argument("--arm-k", type=int, default=20)
    e.add_argument("--rerank-k", type=int, default=20)
    e.add_argument("--rerank-model", default=RERANK_MODEL)
    e.add_argument(
        "--rerank-chars", type=int, default=None, help="pass only the first N characters of a passage"
    )
    e.add_argument("--no-rerank", action="store_true")
    e.add_argument("--frozen", default=None, help="version label; required to score the held-out split")
    e.add_argument(
        "--arms",
        default="bm25,dense",
        help="comma-separated arms to fuse, each with an optional weight: bm25, dense:2, headings",
    )
    e.set_defaults(fn=cmd_eval)

    fr = sub.add_parser("freshness", help="compare the indexed corpus with a newer commit")
    fr.add_argument("--commit", required=True)
    fr.set_defaults(fn=cmd_freshness)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
