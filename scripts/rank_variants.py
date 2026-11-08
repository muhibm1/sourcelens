"""Score reordering rules for the step from the pooled 20-40 passages to the top five.

Usage, from the repository root with the index and database up:
  python scripts/rank_variants.py dump  /tmp/rank.pkl dev dev2   # one reranker pass, slow
  python scripts/rank_variants.py score /tmp/rank.pkl dev dev2   # every rule, instant

The dump runs `bge-reranker-base` once over everything fusion pools (arm_k 20, up to 40
passages) and stores the scores, so every rule below is scored on the same reranker output.
Never pass the held-out split.
"""

import math
import pickle
import sys
from pathlib import Path

from sourcelens import store
from sourcelens.embed import Reranker
from sourcelens.eval import gold as gold_mod
from sourcelens.eval import metrics
from sourcelens.retrieve import Retriever, rrf


def dump(path: str, splits: list[str]) -> None:
    """Retrieve every question once and keep the stage lists and the reranker scores."""
    rr, seen = Reranker("BAAI/bge-reranker-base"), {}
    score = rr.score

    def keep(q, texts):
        """Score as usual and remember the scores."""
        s = score(q, texts)
        seen["s"] = [float(x) for x in s]
        return s

    rr.score = keep
    with store.connect(None) as con:
        r = Retriever(con, "heading+", Path("index-bge-base"), reranker=rr)
        for split in splits:
            res = []
            for it in gold_mod.load(Path(f"gold/{split}.jsonl")):
                st = r.stages(it.question, arm_k=20, rerank_k=40)
                rows = store.fetch_chunks(con, list({c for v in st.values() for c in v}))
                res.append({"item": it, "stages": st, "scores": seen["s"], "rows": rows})
            pickle.dump(res, open(f"{path}.{split}", "wb"))


def rules(st: dict, scores: list[float]) -> dict[str, list[str]]:
    """Every reordering rule, as a ranked list of chunk ids."""
    fused = st["fused"]
    head = fused[: len(scores)]
    sc = dict(zip(head, scores, strict=True))
    out = {"bm25": st["bm25"], "dense": st["dense"], "fused": fused}
    for n in (10, 20, 30, 40):
        out[f"rerank top {n}"] = sorted(fused[:n], key=lambda c: (-sc[c], c)) + fused[n:]
    rr40 = out["rerank top 40"]
    for w in (0.25, 0.5, 1.0):
        out[f"rrf(rerank, fused) w{w}"] = [c for c, _ in rrf([rr40, fused], weights=[1.0, w])]
    out["rrf(rerank, dense) w0.5"] = [c for c, _ in rrf([rr40, st["dense"]], weights=[1.0, 0.5])]
    for n in (20, 30):
        out[f"top {n}: score - 0.5 log(rank)"] = (
            sorted(fused[:n], key=lambda c: (-(sc[c] - 0.5 * math.log(1 + fused.index(c))), c)) + fused[n:]
        )
    for a in (0.5, 1.0):
        out[f"score - {a} log(fused rank)"] = (
            sorted(head, key=lambda c: (-(sc[c] - a * math.log(1 + fused.index(c))), c)) + fused[len(head) :]
        )
    return out


def score(path: str, splits: list[str]) -> None:
    """Print recall and MRR for every rule on every split."""
    for split in splits:
        res = pickle.load(open(f"{path}.{split}", "rb"))
        results = [
            metrics.score_question(r["item"], rules(r["stages"], r["scores"]), r["rows"].__getitem__)
            for r in res
        ]
        names = tuple(rules(res[0]["stages"], res[0]["scores"]))
        s = metrics.summarise(results, names)
        print(f"=== {split}")
        for n in names:
            row = s["stages"][n]
            keys = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10")
            print(f"{n:30}" + "".join(f"{row[k]:7.3f}" for k in keys))


if __name__ == "__main__":
    if any("heldout" in s for s in sys.argv[3:]):
        sys.exit("never score the held-out split to steer a change")
    {"dump": dump, "score": score}[sys.argv[1]](sys.argv[2], sys.argv[3:])
