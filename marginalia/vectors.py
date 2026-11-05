"""Exact dense search over a matrix of unit vectors kept on disk.

At the scale of one handbook (tens of thousands of chunks, 384 dimensions) an exact dot product
over the whole matrix takes a few milliseconds and returns the true nearest neighbours. An
approximate index (HNSW in pgvector, say) trades some of that recall for speed, and the retrieval
ceiling measured here is exactly the number such an index would be measured against. The store
is one `.npy` matrix plus the chunk ids in the same order, per chunking strategy.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class VectorIndex:
    """Chunk ids and their unit vectors, in step."""

    def __init__(self, ids: list[str], matrix: np.ndarray, model: str):
        if len(ids) != matrix.shape[0]:
            raise ValueError("ids and matrix rows differ")
        self.ids = ids
        self.matrix = matrix.astype(np.float32, copy=False)
        self.model = model
        self._pos = {cid: i for i, cid in enumerate(ids)}

    @classmethod
    def load(cls, root: Path, strategy: str) -> VectorIndex:
        """Read `<root>/<strategy>.npy` and its sidecar."""
        meta = json.loads((root / f"{strategy}.json").read_text())
        matrix = np.load(root / f"{strategy}.npy")
        return cls(meta["ids"], matrix, meta["model"])

    def save(self, root: Path, strategy: str) -> None:
        """Write the matrix and the sidecar with ids and model name."""
        root.mkdir(parents=True, exist_ok=True)
        np.save(root / f"{strategy}.npy", self.matrix)
        (root / f"{strategy}.json").write_text(json.dumps({"ids": self.ids, "model": self.model}))

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        """The `k` chunk ids with the highest cosine similarity to `query`, best first."""
        if self.matrix.shape[0] == 0:
            return []
        sims = self.matrix @ query.astype(np.float32)
        k = min(k, sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self.ids)
