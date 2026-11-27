import numpy as np
import pytest

from rag_engine.config import Settings
from rag_engine.engine import Engine


class FixtureModels:
    fingerprint = "fixture-v1"

    def encode(self, texts):
        return np.asarray(
            [
                [1.0 if word in text.casefold() else 0.01 for word in ("cassette", "satellite", "storage")]
                for text in texts
            ],
            dtype=np.float32,
        )

    def rerank(self, query, texts):
        return [4.0 if "polypropylene" in text else -10.0 for text in texts]


@pytest.fixture
def engine(tmp_path):
    engine = Engine(Settings(data_dir=tmp_path, seed_demo=False), FixtureModels())
    yield engine
    engine.close()
