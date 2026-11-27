"""Prime model weights independently from indexing or serving."""

from rag_engine.config import Settings
from rag_engine.models import TransformerModels

models = TransformerModels(Settings(device="cpu"))
models.encode(["Model warm-up"])
models.rerank("Model warm-up", ["Review the indexed passage."])
print("Pinned embedding and reranking models are ready.")
