"""Local embeddings and reranking through fastembed (ONNX, CPU, nothing leaves the machine).

The embedding model is BAAI/bge-small-en-v1.5 (384 dimensions, MIT licence); the reranker is
BAAI/bge-reranker-base (MIT). Both are downloaded once from Hugging Face into fastembed's cache
and run offline after that. Vectors are L2-normalised so cosine similarity is a dot product.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

EMBED_MODEL = "BAAI/bge-base-en-v1.5"  # bge-small until round three; see docs/retrieval-report.md
RERANK_MODEL = "BAAI/bge-reranker-base"

# Models trained with a task prefix on each side; fastembed does not add these itself.
# (passage prefix, query prefix), keyed by the fastembed model name.
PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-ai/nomic-embed-text-v1.5": ("search_document: ", "search_query: "),
    "nomic-ai/nomic-embed-text-v1.5-Q": ("search_document: ", "search_query: "),
    "nomic-ai/nomic-embed-text-v1": ("search_document: ", "search_query: "),
}


class Embedder:
    """Embeds passages and queries with one local model; passages in batches."""

    def __init__(self, model: str = EMBED_MODEL):
        from fastembed import TextEmbedding

        self.model = model
        self.passage_prefix, self.query_prefix = PREFIXES.get(model, ("", ""))
        self._m = TextEmbedding(model_name=model)

    def passages(self, texts: Iterable[str], batch_size: int = 64) -> np.ndarray:
        """Embed passages (with the model's passage prefix); rows are unit vectors in the order given."""
        prefixed = [self.passage_prefix + t for t in texts]
        vecs = np.asarray(list(self._m.embed(prefixed, batch_size=batch_size)), dtype=np.float32)
        return _normalise(vecs)

    def query(self, text: str) -> np.ndarray:
        """Embed one query with the model's query prefix."""
        vec = np.asarray(list(self._m.query_embed([self.query_prefix + text]))[0], dtype=np.float32)
        return _normalise(vec[None, :])[0]


class Reranker:
    """Scores (query, passage) pairs together with a cross-encoder; higher is more relevant."""

    def __init__(self, model: str = RERANK_MODEL):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = model
        self._m = TextCrossEncoder(model_name=model)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One relevance score per passage, in the order given."""
        if not texts:
            return []
        return [float(s) for s in self._m.rerank(query, list(texts))]


def _normalise(vecs: np.ndarray) -> np.ndarray:
    """Divide each row by its length; a zero row stays zero."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms
