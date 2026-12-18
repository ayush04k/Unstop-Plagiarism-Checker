"""Text -> unit-length vectors (embeddings).

An embedding model reads a passage and outputs a list of numbers (384 for MiniLM) such that passages with
similar MEANING get vectors pointing in similar directions. We L2-normalise the vectors, so the dot product
of two vectors equals their cosine similarity (1.0 = identical direction, ~0 = unrelated).
"""
import logging
from typing import List, Optional

import numpy as np

from .error_tracking import RECOVERED, track_exception

log = logging.getLogger("integrity.embedding")


class TruncationWarning(Exception):
    """Recorded (not raised) when a chunk is longer than the model can read."""


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", batch_size: int = 32):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self.n_truncated = 0

    @property
    def model(self):
        if self._model is None:                       # lazy: importing torch is slow and not always needed
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _check_truncation(self, texts: List[str]) -> None:
        """Models silently ignore everything past max_seq_length. Detect and record it instead."""
        limit = self.model.max_seq_length
        lengths = [len(ids) for ids in self.model.tokenizer(texts, truncation=False)["input_ids"]]
        too_long = [i for i, n in enumerate(lengths) if n > limit]
        if too_long:
            self.n_truncated += len(too_long)
            track_exception("embedding.truncation",
                            TruncationWarning(f"{len(too_long)} chunk(s) exceed {limit} tokens and were truncated "
                                              f"(longest {max(lengths)} tokens, model {self.model_name})"),
                            RECOVERED)

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype="float32")
        self._check_truncation(texts)
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        return vectors.astype("float32")
