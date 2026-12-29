"""Exact dense search over a matrix of unit vectors kept on disk.

At the scale of one handbook (tens of thousands of chunks, 384 dimensions) an exact dot product
over the whole matrix takes a few milliseconds and returns the true nearest neighbours. An
approximate index (HNSW in pgvector, say) trades some of that recall for speed, and the retrieval
ceiling measured here is exactly the number such an index would be measured against. The store
is one `.npy` matrix plus the chunk ids in the same order, per chunking strategy.
"""

from __future__ import annotations

import hashlib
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

    def search(self, query: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        """The `k` chunk ids with the highest cosine similarity to `query`, best first.

        With `allowed`, every other row is masked out before the top `k` is taken, so a
        forbidden passage never occupies a rank.
        """
        if self.matrix.shape[0] == 0:
            return []
        sims = self.matrix @ query.astype(np.float32)
        if allowed is not None:
            mask = np.fromiter((cid in allowed for cid in self.ids), dtype=bool, count=len(self.ids))
            if not mask.any():
                return []
            sims = np.where(mask, sims, -np.inf)
            k = min(k, int(mask.sum()))
        k = min(k, sims.shape[0])
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self.ids)


def text_key(text: str) -> str:
    """The cache key of an embedded text: a hash of the text itself."""
    return hashlib.sha1(text.encode(), usedforsecurity=False).hexdigest()


class VectorCache:
    """Vectors keyed by the text that produced them, so re-chunking re-embeds only what changed."""

    def __init__(self, model: str, keys: list[str], matrix: np.ndarray):
        self.model = model
        self.keys = keys
        self.matrix = matrix.astype(np.float32, copy=False)
        self._pos = {k: i for i, k in enumerate(keys)}

    @classmethod
    def load(cls, root: Path, model: str) -> VectorCache:
        """Read `<root>/cache.npy` and its sidecar; an empty cache if none exists or the model differs."""
        meta_path, mat_path = root / "cache.json", root / "cache.npy"
        if meta_path.exists() and mat_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("model") == model:
                return cls(model, meta["keys"], np.load(mat_path))
        return cls(model, [], np.zeros((0, 0), dtype=np.float32))

    def save(self, root: Path) -> None:
        """Write the cache."""
        root.mkdir(parents=True, exist_ok=True)
        np.save(root / "cache.npy", self.matrix)
        (root / "cache.json").write_text(json.dumps({"model": self.model, "keys": self.keys}))

    def missing(self, texts: list[str]) -> list[str]:
        """The distinct texts not yet in the cache, in first-seen order."""
        seen: set[str] = set()
        out: list[str] = []
        for t in texts:
            k = text_key(t)
            if k not in self._pos and k not in seen:
                seen.add(k)
                out.append(t)
        return out

    def add(self, texts: list[str], vectors: np.ndarray) -> None:
        """Append vectors for texts not yet cached."""
        if not texts:
            return
        self.matrix = vectors if self.matrix.size == 0 else np.vstack([self.matrix, vectors])
        for t in texts:
            self._pos[text_key(t)] = len(self.keys)
            self.keys.append(text_key(t))

    def matrix_for(self, texts: list[str]) -> np.ndarray:
        """Rows for `texts`, in order; every text must be cached."""
        return self.matrix[[self._pos[text_key(t)] for t in texts]]
