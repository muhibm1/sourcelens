"""Fusion and the vector index, with no model and no database."""

import numpy as np

from marginalia.retrieve import rerank_order, rrf
from marginalia.vectors import VectorIndex


def test_rrf_rewards_agreement_and_keeps_singletons():
    """A chunk both arms rank rises above one arm's favourite; a singleton survives."""
    fused = rrf([["a", "b", "c"], ["b", "d"]])
    ids = [cid for cid, _ in fused]
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c", "d"}


def test_rrf_weights_let_one_arm_outvote_another():
    """With the dense arm weighted 3, its first pick beats a chunk two unweighted arms agree on."""
    fused = rrf([["a", "b"], ["b", "c"], ["d"]], weights=[1.0, 1.0, 3.0])
    assert [cid for cid, _ in fused][0] == "d"


def test_rrf_ties_break_by_id():
    """Equal scores come out in id order so runs are reproducible."""
    fused = rrf([["z", "y"], ["y", "z"]])
    assert [cid for cid, _ in fused] == ["y", "z"]


def test_vector_index_exact_search_and_roundtrip(tmp_path):
    """Nearest rows come back best first, and a saved index loads identically."""
    m = np.array([[1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    idx = VectorIndex(["x", "y", "z"], m, "test-model")
    assert idx.search(np.array([0, 1], dtype=np.float32), 2) == [("y", 1.0), ("z", 0.800000011920929)]
    idx.save(tmp_path, "s")
    back = VectorIndex.load(tmp_path, "s")
    assert back.ids == idx.ids and back.model == "test-model"
    assert np.array_equal(back.matrix, idx.matrix)


def test_bm25_discounts_common_words_and_long_chunks():
    """A rare query word outranks a common one, and a shorter chunk with the same counts ranks first."""
    from marginalia.bm25 import BM25

    docs = [
        ("short", ["flight", "book", "travel"]),
        ("long", ["flight", "book", "travel"] + ["travel"] * 30),
        ("other", ["meal", "travel", "travel"]),
    ]
    idx = BM25(docs)
    assert [cid for cid, _ in idx.search(["flight"], 3)] == ["short", "long"]
    assert idx.idf["travel"] < idx.idf["flight"]
    assert idx.search(["nowhere"], 3) == []


def test_vector_cache_embeds_each_text_once(tmp_path):
    """Only unseen texts are reported missing, and rows come back in request order."""
    from marginalia.vectors import VectorCache

    c = VectorCache.load(tmp_path, "m")
    assert c.missing(["a", "b", "a"]) == ["a", "b"]
    c.add(["a", "b"], np.array([[1, 0], [0, 1]], dtype=np.float32))
    c.save(tmp_path)
    back = VectorCache.load(tmp_path, "m")
    assert back.missing(["b", "c"]) == ["c"]
    assert back.matrix_for(["b", "a"]).tolist() == [[0, 1], [1, 0]]
    assert VectorCache.load(tmp_path, "other-model").keys == []


def test_embedder_adds_the_prefixes_a_model_was_trained_with(monkeypatch):
    """nomic texts get search_document / search_query in front; bge texts are passed through untouched."""
    import numpy as np

    from marginalia import embed

    seen: list[list[str]] = []

    class FakeModel:
        def __init__(self, model_name: str):
            pass

        def embed(self, texts, batch_size=64):
            seen.append(list(texts))
            return [np.ones(3) for _ in texts]

        def query_embed(self, texts):
            seen.append(list(texts))
            return [np.ones(3) for _ in texts]

    monkeypatch.setattr("fastembed.TextEmbedding", FakeModel)
    e = embed.Embedder("nomic-ai/nomic-embed-text-v1.5")
    e.passages(["a passage"])
    e.query("a question")
    assert seen == [["search_document: a passage"], ["search_query: a question"]]
    seen.clear()
    e = embed.Embedder("BAAI/bge-base-en-v1.5")
    e.passages(["a passage"])
    e.query("a question")
    assert seen == [["a passage"], ["a question"]]


def test_clauses_split_only_at_a_second_question():
    """'and' between two questions splits; 'and' inside a noun phrase does not; short parts are kept whole."""
    from marginalia.retrieve import clauses, interleave

    assert clauses("How long is parental leave, and can I ease back in part time afterwards?") == [
        "How long is parental leave",
        "can I ease back in part time afterwards",
    ]
    assert clauses("Is there any money to set up a desk and chair at home?") == [
        "Is there any money to set up a desk and chair at home?"
    ]
    assert clauses("Where did the extra day off for family and friends come from?") == [
        "Where did the extra day off for family and friends come from?"
    ]
    assert interleave([["a", "b", "c"], ["b", "d"]]) == ["a", "b", "d", "c"]


def test_rerank_order_with_no_prior_is_the_reranker_alone():
    assert rerank_order(["a", "b", "c"], [0.1, 0.9, 0.5], prior=0) == ["b", "c", "a"]


def test_rerank_prior_breaks_near_ties_toward_the_fused_order():
    # b scores a hair above a, but a was fused first: the prior keeps a ahead
    assert rerank_order(["a", "b"], [1.00, 1.05], prior=0.5) == ["a", "b"]
    # a clear reranker win still overrides the fused order
    assert rerank_order(["a", "b"], [1.0, 3.0], prior=0.5) == ["b", "a"]
