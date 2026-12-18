"""A small wrapper around FAISS with a pure-NumPy fallback.

Flat index  = exact search: compares the query with every stored vector. Perfect accuracy, cost grows linearly.
HNSW index  = approximate search over a layered "small-world" graph: far faster at scale, tiny accuracy loss.
Inner product on unit vectors == cosine similarity, so both return cosine scores directly.
"""
import logging
from typing import Tuple

import numpy as np

log = logging.getLogger("integrity.index")

try:
    import faiss                                   # faiss-cpu
except ImportError:                                # pragma: no cover - exercised only where FAISS is missing
    faiss = None


class VectorIndex:
    def __init__(self, dim: int, index_type: str = "flat", hnsw_m: int = 32, ef_search: int = 64):
        self.dim, self.index_type = dim, index_type
        self._vectors = None
        if faiss is None:
            log.warning("faiss not installed: falling back to NumPy exact search (fine below ~100k vectors)")
            self.backend, self._index = "numpy", None
            self._store = np.zeros((0, dim), dtype="float32")
        elif index_type == "hnsw":
            self.backend = "faiss-hnsw"
            self._index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self._index.hnsw.efSearch = ef_search
        else:
            self.backend = "faiss-flat"
            self._index = faiss.IndexFlatIP(dim)

    def __len__(self) -> int:
        return len(self._store) if self._index is None else int(self._index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype="float32")
        if self._index is None:
            self._store = np.vstack([self._store, vectors])
        else:
            self._index.add(vectors)

    def search(self, queries: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (scores, ids), each shape (n_queries, k), best first. ids == -1 means 'no result'."""
        queries = np.ascontiguousarray(queries, dtype="float32")
        k = max(1, min(k, len(self)))
        if self._index is not None:
            return self._index.search(queries, k)
        sims = queries @ self._store.T
        ids = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, ids, axis=1), ids
