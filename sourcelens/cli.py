"""The command line: fetch the corpus, index it, search it, evaluate it.

    sourcelens fetch  --commit <sha>                 # pinned handbook sections into corpus/handbook
    sourcelens index  --strategy heading+            # chunk, store in Postgres, embed into index/
    sourcelens search --strategy heading+ "question" # ranked hits with every stage's rank
    sourcelens eval   --gold gold/dev.jsonl          # per-stage recall, coverage, MRR; JSON report
    sourcelens check-gold --gold gold/dev.jsonl      # every anchor still quotes its file
    sourcelens eval-access --gold gold/dev.jsonl     # a denied asker never sees a forbidden passage
    sourcelens search "..." --as finance            # ask as a member of some groups
    sourcelens freshness --commit <newer sha>        # what a newer handbook does to pages, chunks and gold
    sourcelens answer "question"                     # rewrite, retrieve, answer with citations
    sourcelens eval-answers --gold gold/dev2.jsonl   # prints the estimated cost and stops unless --yes

The two model commands are the only ones that can spend money. Both print the estimate first; a run
needs `--yes`; every reply is recorded in `replay/<model>.jsonl` and a rerun replays it for free.

Exit codes: 0 ran to completion (an evaluation that ran is 0 whatever the numbers say), 1 for a
broken input (missing corpus, unsound gold set, unreachable database), 2 for a usage error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import answer as ans
from . import corpus, deep, freshness, store, wixqa
from .access import Policy, parse_groups
from .chunking import STRATEGIES, chunk
from .embed import EMBED_MODEL, RERANK_MODEL, Embedder, Reranker
from .eval import access as access_mod
from .eval import answers as answers_mod
from .eval import citations as citations_mod
from .eval import gold as gold_mod
from .eval import metrics
from .eval import wixqa as wixqa_eval
from .retrieve import RANK_PRIOR, STAGES, Retriever
from .vectors import VectorCache, VectorIndex

CORPUS = Path("corpus/handbook")
INDEX = Path("index")
REPORTS = Path("reports")
REPLAY = Path("replay")
EMBED_BLOCK = 1000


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
        return _fail(f"no corpus at {args.corpus}; run `sourcelens fetch` first")
    manifest = corpus.Manifest.read(manifest_path)
    t0 = time.perf_counter()
    chunks = []
    for f in corpus.markdown_files(args.corpus, manifest.sections, manifest.root):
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
    for i in range(0, len(new), EMBED_BLOCK):
        block = new[i : i + EMBED_BLOCK]
        cache.add(block, emb.passages(block, batch_size=args.batch_size))
        cache.save(args.index)  # after every block, so an interrupted run resumes where it stopped
        if len(new) > EMBED_BLOCK:
            print(f"  embedded {min(i + EMBED_BLOCK, len(new))} of {len(new)}", flush=True)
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
            hits = r.search(args.question, k=args.k, groups=parse_groups(args.as_groups))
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
        "split": args.split,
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
                    rank_prior=args.rank_prior,
                    arms=args.arms,
                )
                results, lat = [], []
                stage_ms: dict[str, list[float]] = {}
                for item in items:
                    t0 = time.perf_counter()
                    st = r.stages(item.question, arm_k=args.arm_k, rerank_k=args.rerank_k, split=args.split)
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
                    "rank_prior": args.rank_prior,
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


def cmd_eval_deep(args: argparse.Namespace) -> int:
    """Score deep retrieval (model expand, local pool, model judge) per stage; model calls."""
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
    calls = len(items) * ((not args.no_expand) + (not args.no_judge))
    if args.via == "cli":
        print(
            f"plan: {len(items)} questions, up to {calls} model calls on {args.model} through the "
            "claude command line (subscription, no API credit)"
        )
    elif not args.yes:
        est = ans.estimate(len(items), args.pool_k * args.judge_chars, model=args.model, rewrite_step=True)
        _print_estimate(est, False)
        return 1
    if problems := gold_mod.check_anchors(items, args.corpus):
        return _fail(f"gold set unsound ({len(problems)} anchors); run check-gold")
    try:
        with store.connect(args.database_url) as con:
            if store.count(con, args.strategy) == 0:
                return _fail(f"{args.strategy} is not indexed")
            reranker = Reranker(args.rerank_model) if args.cross_encode else None
            base = Retriever(con, args.strategy, args.index, reranker=reranker)
            d = deep.DeepRetriever(
                base,
                _provider(args),
                arm_k=args.arm_k,
                pool_k=args.pool_k,
                judge_chars=args.judge_chars,
                expand_on=not args.no_expand,
                judge_on=not args.no_judge,
                cross_encode=args.cross_encode,
                judge_provider=_provider(argparse.Namespace(**{**vars(args), "model": args.judge_model}))
                if args.judge_model
                else None,
            )
            t0 = time.perf_counter()
            runs = d.run_many([it.question for it in items], workers=args.workers)
            wall = time.perf_counter() - t0
            results = []
            for item, r in zip(items, runs, strict=True):
                ids = {cid for ids in r.stages.values() for cid in ids}
                rows = store.fetch_chunks(con, list(ids))
                results.append(metrics.score_question(item, r.stages, rows.__getitem__))
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    except (LookupError, RuntimeError) as e:
        return _fail(str(e))
    stages = tuple(results[0].gold_ranks) if results else ()
    summary = metrics.summarise(results, stages)
    summary["by_kind@5"] = {s: metrics.by_kind(results, s) for s in stages}
    summary["latency_ms"] = {
        "p50": round(wall * 1000 / max(len(items), 1), 1),
        "p95": round(wall * 1000 / max(len(items), 1), 1),
        "by_stage_p50": {
            n: round(sorted(r.timings.get(n, 0.0) for r in runs)[len(runs) // 2], 1)
            for n in ("expand", "local", "judge")
        },
    }
    summary["per_question"] = {
        res.item.id: {s: res.first(s) for s in stages}
        | {
            "queries": list(run.expansion.queries) if run.expansion else [],
            "passage": run.expansion.passage if run.expansion else "",
            "picks": run.picks,
        }
        for res, run in zip(results, runs, strict=True)
        if res.item.kind != "trap"
    }
    _print_summary(args.strategy, summary, stages)
    report = {
        "gold": str(args.gold),
        "gold_sha256": gold_mod.sha256(args.gold),
        "frozen": args.frozen,
        "model": args.model,
        "via": args.via,
        "arm_k": args.arm_k,
        "pool_k": args.pool_k,
        "judge_chars": args.judge_chars,
        "expand": not args.no_expand,
        "judge": not args.no_judge,
        "judge_model": args.judge_model or args.model,
        "cross_encode": args.cross_encode,
        "index": str(args.index),
        "strategy": args.strategy,
        "summary": summary,
    }
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"deep-{args.gold.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nreport: {out}")
    return 0


def cmd_eval_citations(args: argparse.Namespace) -> int:
    """Check, with a second model, that each citation in an answer report supports its claim."""
    data = json.loads(args.report.read_text())
    pq = data["summary"]["per_question"]
    if not any(q.get("shown") for q in pq):
        return _fail(f"{args.report} records no shown passages; rerun eval-answers to produce one")
    if args.via != "cli" and not args.yes:
        return _fail("the API route needs --yes; the cli route bills the subscription")
    ids = sorted({c for q in pq for c in q.get("shown", [])})
    try:
        with store.connect(args.database_url) as con:
            rows = store.fetch_chunks(con, ids)
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    text_of = {cid: r["text"] for cid, r in rows.items()}
    try:
        out = citations_mod.run(pq, text_of, _provider(args), workers=args.workers)
    except (LookupError, RuntimeError) as e:
        return _fail(str(e))
    code_only = data["summary"].get("citation_precision")
    print(
        f"{out['answers_checked']} answers, {out['citations']} citations checked by {args.model}\n"
        f"citations supporting their claim     {out['supported_share']}\n"
        f"answers fully supported              {out['answers_fully_supported']} of {out['answers_checked']}\n"
        f"unreadable verdicts                  {out['unreadable']}\n"
        f"code-only precision (gold anchor)    {code_only}"
    )
    report = {"answers_report": str(args.report), "model": args.model, "via": args.via, **out}
    REPORTS.mkdir(exist_ok=True)
    dest = REPORTS / f"citations-{args.report.stem}.json"
    dest.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"report: {dest}")
    return 0


def cmd_wixqa_corpus(args: argparse.Namespace) -> int:
    """Turn the downloaded WixQA knowledge base into a corpus the index command reads."""
    if bad := wixqa.check_pins(args.source):
        return _fail("; ".join(bad))
    m = wixqa.build_corpus(args.source, args.corpus)
    print(f"wrote {m.files} articles from revision {m.commit[:12]} into {args.corpus}")
    return 0


def cmd_eval_wixqa(args: argparse.Namespace) -> int:
    """Score one system on one WixQA question set; model prompts are queued, never called from here."""
    if bad := wixqa.check_pins(args.source):
        return _fail("; ".join(bad))
    if args.set == "expertwritten" and not args.frozen:
        return _fail("the expert-written set is scored only for a frozen version; pass --frozen <commit>")
    questions = wixqa.load_questions(args.source / f"wixqa_{args.set}/test.jsonl", args.set[:3])
    if args.sample:
        import hashlib

        questions = sorted(questions, key=lambda q: hashlib.sha256(q.question.encode()).hexdigest())
        questions = questions[args.offset : args.offset + args.sample]

    def provider(model: str) -> ans.BatchProvider:
        return ans.BatchProvider(args.replay_dir / f"{model}.jsonl", args.pending / model, model)

    try:
        with store.connect(args.database_url) as con:
            runner = wixqa_eval.Runner(
                con,
                args.index,
                wixqa.article_index(args.corpus),
                expand=provider(args.expand_model),
                judge=provider(args.judge_model),
                answerer=provider(args.answer_model),
                checker=provider(args.check_model),
                passages=args.k,
                max_claims=args.max_claims,
                arm_k=args.arm_k,
                pool_k=args.pool_k,
            )
            results = runner.retrieve(args.system, questions)
            if args.answers:
                runner.answer(args.system, results)
            if args.check:
                runner.check(results)
    except wixqa_eval.Pending as e:
        print(f"PENDING: {e} under {args.pending}; record the replies and run again")
        return 3
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    summary = wixqa_eval.summarise(results)
    print(json.dumps(summary, indent=1))
    report = {
        "dataset": wixqa.DATASET,
        "revision": wixqa.REVISION,
        "set": args.set,
        "sample": args.sample,
        "offset": args.offset,
        "system": args.system,
        "frozen": args.frozen,
        "models": {
            "expand": args.expand_model,
            "judge": args.judge_model,
            "answer": args.answer_model,
            "check": args.check_model,
        },
        "k": args.k,
        "max_claims": args.max_claims,
        "arm_k": args.arm_k,
        "pool_k": args.pool_k,
        "summary": summary,
        "per_question": [r.as_dict() for r in results],
    }
    REPORTS.mkdir(exist_ok=True)
    out = args.out or REPORTS / f"wixqa-{args.set}-{args.system}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"report: {out}")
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


def _provider(args: argparse.Namespace) -> ans.Provider:
    """The recorded provider: replay-only with --replay-only, else the real call behind the record.

    Each route keeps its own record, so a reply from the command line never stands in for an API
    reply or the other way round.
    """
    suffix = "" if args.via == "api" else f"-{args.via}"
    path = args.replay or REPLAY / f"{args.model}{suffix}.jsonl"
    if args.replay_only:
        inner = None
    elif args.via == "cli":
        inner = ans.CliProvider(args.model)
    else:
        inner = ans.AnthropicProvider(args.model, args.effort)
    return ans.ReplayProvider(path, inner)


def _print_estimate(est: dict, yes: bool, via: str = "api") -> int | None:
    """Print the plan; return 1 when an API run must stop for a go-ahead, None to continue."""
    if via == "cli":
        print(
            f"plan: {est['questions']} questions, {est['calls']} model calls on {est['model']} "
            "through the claude command line (subscription, no API credit)"
        )
        return None
    price = f"${est['dollars']:.4f}" if est["priced"] else "unpriced model, cost unknown"
    print(
        f"plan: {est['questions']} questions, {est['calls']} model calls on {est['model']}, "
        f"about {est['input_tokens']:,} input and {est['output_tokens']:,} output tokens, "
        f"estimated {price} (replayed calls cost nothing)"
    )
    if not yes:
        print("stopping before the first call; pass --yes to run", file=sys.stderr)
        return 1
    return None


def cmd_answer(args: argparse.Namespace) -> int:
    """Answer one question with citations, rewriting it first unless --no-rewrite."""
    est = ans.estimate(1, args.k * 1500, model=args.model, rewrite_step=not args.no_rewrite)
    if (stop := _print_estimate(est, args.yes, args.via)) is not None:
        return stop
    try:
        with store.connect(args.database_url) as con:
            r = Retriever(
                con, args.strategy, args.index, reranker=Reranker(args.rerank_model), arms=args.arms
            )
            provider = _provider(args)
            ledger = ans.Ledger(provider.model, billed=provider.billed)
            query = args.question
            if not args.no_rewrite:
                query, c = ans.rewrite(provider, args.question)
                ledger.add(c)
                print(f"rewritten: {query}")
            hits = r.search(query, k=args.k, groups=parse_groups(args.as_groups))
            rows = [h.row | {"chunk_id": h.chunk_id} for h in hits]
            a = ans.answer(provider, args.question, rows, ans.ANSWER_PROMPTS[args.answer_prompt])
            if a.completion:
                ledger.add(a.completion)
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    except LookupError as e:
        return _fail(str(e))
    print()
    print(a.text)
    print()
    for n in a.citations:
        row = rows[n - 1]
        print(f"[{n}] {row['path']}" + (f" > {row['heading_path']}" if row.get("heading_path") else ""))
    print(f"\n{json.dumps(ledger.as_dict())}")
    return 0


def cmd_eval_answers(args: argparse.Namespace) -> int:
    """Run the model step over a gold set; estimate first, stop without --yes."""
    if "heldout" in args.gold.name and not args.frozen:
        return _fail("the held-out split is scored only for a frozen version; pass --frozen <version>")
    try:
        items = gold_mod.load(args.gold)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        return _fail(f"{args.gold}: {e}")
    est = ans.estimate(len(items), args.k * 1500, model=args.model, rewrite_step=not args.no_rewrite)
    if (stop := _print_estimate(est, args.yes, args.via)) is not None:
        return stop
    if problems := gold_mod.check_anchors(items, args.corpus):
        return _fail(f"gold set unsound ({len(problems)} anchors); run check-gold")
    try:
        with store.connect(args.database_url) as con:
            if store.count(con, args.strategy) == 0:
                return _fail(f"{args.strategy} is not indexed")
            r = Retriever(
                con, args.strategy, args.index, reranker=Reranker(args.rerank_model), arms=args.arms
            )
            provider = _provider(args)
            deep_rows: dict[str, list[dict]] = {}
            if args.deep:
                d = deep.DeepRetriever(
                    r,
                    _provider(argparse.Namespace(**{**vars(args), "model": ans.DEFAULT_MODEL})),
                    judge_provider=_provider(argparse.Namespace(**{**vars(args), "model": deep.JUDGE_MODEL})),
                )
                qs = [it.question for it in items]
                for q, res in zip(qs, d.run_many(qs), strict=True):
                    ids = res.stages["judged"][: max(args.k, 20)]
                    rows = store.fetch_chunks(con, ids)
                    deep_rows[q] = [rows[c] for c in ids]

            def retrieve(q: str) -> list[dict]:
                if args.deep:
                    return deep_rows[q]
                return [h.row | {"chunk_id": h.chunk_id} for h in r.search(q, k=max(args.k, 20))]

            def progress(qr: answers_mod.QuestionResult) -> None:
                mark = "refused" if qr.answer.refused else ("ok" if qr.cited_correct else "miss")
                print(f"  {qr.id:8} {mark}", file=sys.stderr)

            summary = answers_mod.run(
                items,
                retrieve,
                provider,
                k=args.k,
                rewrite_step=not (args.no_rewrite or args.deep),
                on_question=progress,
                combine=args.combine,
                answer_system=ans.ANSWER_PROMPTS[args.answer_prompt],
                prune_with=_provider(argparse.Namespace(**{**vars(args), "model": args.prune_model}))
                if args.prune_model
                else None,
            )
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    except (LookupError, RuntimeError) as e:
        return _fail(str(e))
    print(answers_mod.render(summary))
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"answers-{args.gold.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    report = {
        "gold": str(args.gold),
        "gold_sha256": gold_mod.sha256(args.gold),
        "strategy": args.strategy,
        "arms": args.arms,
        "index": str(args.index),
        "model": args.model,
        "via": args.via,
        "effort": args.effort if args.via == "api" else None,
        "rewrite": not (args.no_rewrite or args.deep),
        "combine": args.combine,
        "deep": args.deep,
        "prune_model": args.prune_model,
        "answer_prompt": args.answer_prompt,
        "frozen": args.frozen,
        "estimate": est,
        "summary": summary.as_dict(),
    }
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nreport: {out}")
    return 0


def cmd_eval_access(args: argparse.Namespace) -> int:
    """Score the permission filter: recall for authorized askers, leaks for denied ones."""
    try:
        items = gold_mod.load(args.gold)
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        return _fail(f"{args.gold}: {e}")
    if problems := gold_mod.check_anchors(items, args.corpus):
        return _fail(f"gold set unsound ({len(problems)} anchors); run check-gold")
    policy = Policy.load(args.policy) if args.policy else Policy.default()
    try:
        with store.connect(args.database_url) as con:
            if store.count(con, args.strategy) == 0:
                return _fail(f"{args.strategy}: not indexed")
            r = Retriever(
                con,
                args.strategy,
                args.index,
                reranker=None if args.no_rerank else Reranker(args.rerank_model),
                arms=args.arms,
                policy=policy,
            )
            rows: dict[str, dict] = {}
            d = None
            if args.deep:
                d = deep.DeepRetriever(
                    r,
                    _provider(argparse.Namespace(**{**vars(args), "model": ans.DEFAULT_MODEL})),
                    judge_provider=_provider(argparse.Namespace(**{**vars(args), "model": deep.JUDGE_MODEL})),
                )

            def stages(question: str, groups: frozenset[str] | None) -> dict[str, list[str]]:
                if d is not None:
                    st = d.run_many([question], groups=groups, workers=1)[0].stages
                else:
                    st = r.stages(question, arm_k=args.arm_k, rerank_k=args.rerank_k, groups=groups)
                missing = {cid for ids in st.values() for cid in ids} - rows.keys()
                if missing:
                    rows.update(store.fetch_chunks(con, list(missing)))
                return st

            summary = access_mod.run(items, stages, rows.__getitem__, policy, k=5)
    except store.psycopg.Error as e:
        return _fail(f"database: {type(e).__name__}")
    print(access_mod.render(summary))
    REPORTS.mkdir(exist_ok=True)
    out = REPORTS / f"access-{args.gold.stem}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    report = {
        "gold": str(args.gold),
        "gold_sha256": gold_mod.sha256(args.gold),
        "strategy": args.strategy,
        "arms": args.arms,
        "deep": args.deep,
        "index": str(args.index),
        "policy": policy.rules,
        **summary.as_dict(),
    }
    out.write_text(json.dumps(report, indent=1))
    print(f"report: {out}")
    return 1 if args.strict and not summary.clean else 0


def _model_args(p: argparse.ArgumentParser) -> None:
    """Options shared by the two commands that call a model."""
    p.add_argument("--model", default=ans.DEFAULT_MODEL, help=f"default {ans.DEFAULT_MODEL}")
    p.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    p.add_argument("--strategy", choices=STRATEGIES, default="heading+")
    p.add_argument("--arms", default="bm25,dense")
    p.add_argument("--rerank-model", default=RERANK_MODEL)
    p.add_argument("--k", type=int, default=10, help="passages shown to the model (5 before v0.3)")
    p.add_argument("--no-rewrite", action="store_true", help="retrieve with the question as asked")
    p.add_argument("--replay", type=Path, default=None, help="record file; default replay/<model>.jsonl")
    p.add_argument(
        "--replay-only", action="store_true", help="never call the model; fail on an unseen prompt"
    )
    p.add_argument("--yes", action="store_true", help="run after printing the estimate")
    p.add_argument(
        "--answer-prompt",
        choices=["strict", "grounded", "precise", "quoted", "v0.2.0"],
        default="quoted",
        help="quoted (default): each claim quotes a passage, code checks it; strict: refuse unless stated",
    )
    p.add_argument(
        "--via",
        choices=["api", "cli"],
        default="api",
        help="api: Messages API, needs --yes; cli: the claude command line on a subscription",
    )


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch."""
    p = argparse.ArgumentParser(
        prog="sourcelens", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--index", type=Path, default=INDEX)
    p.add_argument("--database-url", default=None, help="defaults to SOURCELENS_DATABASE_URL")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="fetch the pinned corpus")
    f.add_argument("--commit", required=True)
    f.set_defaults(fn=cmd_fetch)

    i = sub.add_parser("index", help="chunk, store and embed one strategy")
    i.add_argument("--strategy", choices=STRATEGIES, required=True)
    i.add_argument(
        "--embed-model", default=EMBED_MODEL, help="a fastembed model; use a separate --index per model"
    )
    i.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="passages per embedding batch; lower it for long-context models",
    )
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("search", help="search one strategy")
    s.add_argument("question")
    s.add_argument("--strategy", choices=STRATEGIES, default="heading+")
    s.add_argument("-k", type=int, default=5)
    s.add_argument("--no-rerank", action="store_true")
    s.add_argument("--rerank-model", default=RERANK_MODEL)
    s.add_argument("--json", action="store_true")
    s.add_argument(
        "--as", dest="as_groups", default=None, help="ask as these groups (comma-separated); see access.py"
    )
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
    e.add_argument(
        "--rank-prior",
        type=float,
        default=RANK_PRIOR,
        help="subtract this times log(1 + fused rank) from each reranker score; 0 turns it off",
    )
    e.add_argument("--no-rerank", action="store_true")
    e.add_argument("--frozen", default=None, help="version label; required to score the held-out split")
    e.add_argument(
        "--arms",
        default="bm25,dense",
        help="comma-separated arms to fuse, each with an optional weight: bm25, dense:2, headings",
    )
    e.add_argument(
        "--split", action="store_true", help="retrieve a two-part question once per part and interleave"
    )
    e.set_defaults(fn=cmd_eval)

    ac = sub.add_parser("eval-access", help="score the permission filter: authorised recall, denied leaks")
    ac.add_argument("--gold", type=Path, default=Path("gold/dev.jsonl"))
    ac.add_argument("--strategy", choices=STRATEGIES, default="heading+")
    ac.add_argument("--arm-k", type=int, default=20)
    ac.add_argument("--rerank-k", type=int, default=20)
    ac.add_argument("--rerank-model", default=RERANK_MODEL)
    ac.add_argument("--no-rerank", action="store_true")
    ac.add_argument("--arms", default="bm25,dense")
    ac.add_argument("--policy", type=Path, default=None, help="JSON section -> groups; default: access.py")
    ac.add_argument("--strict", action="store_true", help="exit 1 on any leak (for a CI gate)")
    ac.add_argument(
        "--deep",
        action="store_true",
        help="score deep retrieval (model calls through the claude command line, recorded in replay/)",
    )
    ac.add_argument("--via", choices=["api", "cli"], default="cli", help=argparse.SUPPRESS)
    ac.add_argument("--replay", type=Path, default=None, help=argparse.SUPPRESS)
    ac.add_argument("--replay-only", action="store_true", help="never call the model")
    ac.add_argument("--effort", default="low", help=argparse.SUPPRESS)
    ac.set_defaults(fn=cmd_eval_access)

    an = sub.add_parser("answer", help="answer one question with citations (model call)")
    an.add_argument("question")
    an.add_argument("--as", dest="as_groups", default=None, help="answer for an asker in these groups")
    _model_args(an)
    an.set_defaults(fn=cmd_answer)

    ea = sub.add_parser("eval-answers", help="score the model step over a gold set (model calls)")
    ea.add_argument("--gold", type=Path, default=Path("gold/dev2.jsonl"))
    ea.add_argument("--frozen", default=None, help="version label; required to score the held-out split")
    ea.add_argument(
        "--combine",
        action="store_true",
        help="interleave passages for the original and the rewritten question instead of replacing",
    )
    ea.add_argument(
        "--prune-model",
        default=None,
        help="a model that checks each citation and drops the ones that do not support their sentence",
    )
    ea.add_argument(
        "--deep", action="store_true", help="retrieve with deep retrieval (expand, pool, judge); no rewrite"
    )
    _model_args(ea)
    ea.set_defaults(fn=cmd_eval_answers)

    dp = sub.add_parser("eval-deep", help="score deep retrieval: model expand, local pool, model judge")
    dp.add_argument("--gold", type=Path, default=Path("gold/dev2.jsonl"))
    dp.add_argument("--frozen", default=None, help="version label; required to score the held-out split")
    dp.add_argument("--arm-k", type=int, default=20, help="candidates per arm per search")
    dp.add_argument("--pool-k", type=int, default=30, help="pooled passages cross-encoded and judged")
    dp.add_argument("--judge-chars", type=int, default=1500, help="characters of each passage the judge sees")
    dp.add_argument("--no-expand", action="store_true", help="search with the question as asked only")
    dp.add_argument(
        "--cross-encode",
        action="store_true",
        help="order the pool with the cross-encoder before the judge (off: measured no better, 5 s slower)",
    )
    dp.add_argument(
        "--judge-model",
        default=deep.JUDGE_MODEL,
        help=f"model for the judge step; default {deep.JUDGE_MODEL}",
    )
    dp.add_argument("--no-judge", action="store_true", help="stop at the cross-encoded pool")
    dp.add_argument("--workers", type=int, default=4, help="model calls in flight at once")
    _model_args(dp)
    dp.set_defaults(fn=cmd_eval_deep)

    ct = sub.add_parser("eval-citations", help="check each citation in an answer report (model calls)")
    ct.add_argument("--report", type=Path, required=True, help="a reports/answers-*.json file")
    ct.add_argument("--workers", type=int, default=4)
    _model_args(ct)
    ct.set_defaults(fn=cmd_eval_citations)

    wc = sub.add_parser("wixqa-corpus", help="build the WixQA help-center corpus from the downloaded files")
    wc.add_argument("--source", type=Path, required=True, help="folder holding the WixQA files")
    wc.set_defaults(fn=cmd_wixqa_corpus)

    wq = sub.add_parser("eval-wixqa", help="score a system against the WixQA answer key")
    wq.add_argument("--source", type=Path, required=True, help="folder holding the WixQA files")
    wq.add_argument("--set", choices=["expertwritten", "simulated", "synthetic"], required=True)
    wq.add_argument("--system", choices=wixqa_eval.SYSTEMS, default="deep")
    wq.add_argument("--sample", type=int, default=0, help="the first N questions by hash; 0 is all")
    wq.add_argument("--offset", type=int, default=0, help="with --sample, skip this many first")
    wq.add_argument("--answers", action="store_true", help="also write and score answers")
    wq.add_argument("--check", action="store_true", help="also count stated facts with the checker model")
    wq.add_argument("--frozen", default=None, help="commit label; required for the expert-written set")
    wq.add_argument("--k", type=int, default=10, help="passages shown to the answerer")
    wq.add_argument("--max-claims", type=int, default=8)
    wq.add_argument("--arm-k", type=int, default=20)
    wq.add_argument("--pool-k", type=int, default=30)
    wq.add_argument("--expand-model", default="claude-haiku-5-5")
    wq.add_argument("--judge-model", default="claude-sonnet-5-5")
    wq.add_argument("--answer-model", default="claude-sonnet-5-5")
    wq.add_argument("--check-model", default="claude-opus-5-5")
    wq.add_argument("--replay-dir", type=Path, default=REPLAY / "wixqa")
    wq.add_argument("--pending", type=Path, default=Path("pending"))
    wq.add_argument("--out", type=Path, default=None)
    wq.set_defaults(fn=cmd_eval_wixqa)

    fr = sub.add_parser("freshness", help="compare the indexed corpus with a newer commit")
    fr.add_argument("--commit", required=True)
    fr.set_defaults(fn=cmd_freshness)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
