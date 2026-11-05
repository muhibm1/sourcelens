"""Fusion and the vector index, with no model and no database."""

import numpy as np

from marginalia.retrieve import rrf
from marginalia.vectors import VectorIndex


def test_rrf_rewards_agreement_and_keeps_singletons():
    """A chunk both arms rank rises above one arm's favourite; a singleton survives."""
    fused = rrf([["a", "b", "c"], ["b", "d"]])
    ids = [cid for cid, _ in fused]
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c", "d"}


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
