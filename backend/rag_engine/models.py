from threading import Lock
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .config import Settings

Vector = NDArray[np.float32]


class Models(Protocol):
    fingerprint: str

    def encode(self, texts: list[str]) -> Vector: ...
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class TransformerModels:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embedding = None
        self.ranker = None
        self.device = None
        self.lock = Lock()
        self.fingerprint = f"{settings.embed_model}@{settings.embed_revision}:cosine-v1"

    def _device(self) -> str:
        if self.device is None:
            import torch

            torch.set_num_threads(self.settings.model_threads)
            requested = self.settings.device
            if requested == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested but no CUDA device is available.")
            self.device = (
                ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
            )
        return self.device

    def encode(self, texts: list[str]) -> Vector:
        with self.lock:
            if self.embedding is None:
                from sentence_transformers import SentenceTransformer

                self.embedding = SentenceTransformer(
                    self.settings.embed_model,
                    revision=self.settings.embed_revision or None,
                    device=self._device(),
                )
            return self.embedding.encode(
                texts,
                batch_size=self.settings.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32, copy=False)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        with self.lock:
            import torch
            from sentence_transformers import CrossEncoder

            if self.ranker is None:
                self.ranker = CrossEncoder(
                    self.settings.rerank_model,
                    revision=self.settings.rerank_revision or None,
                    device=self._device(),
                    max_length=256,
                )
            scores = self.ranker.predict(
                [(query, text) for text in texts],
                batch_size=self.settings.batch_size,
                activation_fn=torch.nn.Identity(),
                show_progress_bar=False,
            )
            return [float(score) for score in scores]
