import json

import httpx
import pytest

from rag_engine.config import Settings
from rag_engine.evaluation import Example, make_sample
from rag_engine.generation import answer


@pytest.mark.parametrize(("provider", "suffix"), [("ollama", "/api/chat"), ("openai", "/chat/completions")])
def test_generation_adapter(provider, suffix, monkeypatch):
    quote = "Cassette storage requires a sealed polypropylene case."

    def respond(request):
        assert request.url.path == suffix
        data = json.loads(request.content)
        assert data["messages"][0]["role"] == "system"
        assert quote in data["messages"][1]["content"]
        content = json.dumps({"claims": [{"text": quote, "quote": quote, "source": 1}]})
        return httpx.Response(
            200,
            json=(
                {"message": {"content": content}, "prompt_eval_count": 80, "eval_count": 26}
                if provider == "ollama"
                else {
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 26},
                }
            ),
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("rag_engine.generation.httpx.Client", lambda **_: client)
    settings = Settings(provider=provider, llm_url="https://fixture.test", llm_model="fixture")
    result = answer(
        {"query": "What does cassette storage require?", "hits": [{"id": "one", "text": quote}]}, settings
    )
    assert result["provider"] == provider
    assert result["usage"] == {"input_tokens": 80, "output_tokens": 26}
    assert result["claims"][0]["chunk_id"] == "one"
    assert result["audit"]["citation_validity"] == 1


def test_ragas_wiring_and_unscored_coverage(monkeypatch):
    ragas = pytest.importorskip("ragas")
    tested = []

    def evaluate(dataset, metrics, **options):
        names = [metric.name for metric in metrics]
        tested.extend(names)
        assert len(dataset.samples) == 1
        assert options["run_config"].max_workers == 1
        return type("Result", (), {"scores": [{name: float("nan") for name in names}]})()

    monkeypatch.setattr(ragas, "evaluate", evaluate)
    settings = Settings(
        judge_provider="openai",
        judge_url="https://fixture.test/v1",
        judge_model="judge",
        judge_embedding_model="embedding",
    )
    response = {
        "abstained": False,
        "answer": "Blue box",
        "hits": [{"text": "Open the blue box."}],
        "audit": {"citation_validity": 1.0, "unsupported_claims": 0},
    }
    report = make_sample(settings, [response], [Example("q", "Which box?", reference="Blue box")])
    assert len(tested) == 5
    assert set(report["ragas"]["scores"]) == set(tested)
    assert report["ragas"]["scores"]["faithfulness"] is None
    assert report["ragas"]["scored_queries"]["faithfulness"] == 0
