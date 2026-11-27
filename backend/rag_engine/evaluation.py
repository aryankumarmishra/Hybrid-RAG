import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .config import Settings
from .retrieval import tokenize


@dataclass(frozen=True, slots=True)
class Example:
    id: str
    question: str
    relevant: dict[str, int] = field(default_factory=dict)
    reference: str | None = None
    reference_contexts: list[str] = field(default_factory=list)


def mean(values: Iterable[float | None]) -> float | None:
    observed = [v for v in values if v is not None]
    return sum(observed) / len(observed) if observed else None


def retrieval_metrics(ranking: list[str], relevant: dict[str, int], k: int) -> dict:
    if k < 1:
        raise ValueError("k must be positive.")
    if not any(grade > 0 for grade in relevant.values()):
        return dict.fromkeys(("precision", "recall", "mrr", "ndcg"))
    grades = [relevant.get(key, 0) for key in dict.fromkeys(ranking[:k])]
    positives = sum(grade > 0 for grade in relevant.values())
    hits = sum(grade > 0 for grade in grades)
    dcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(grades))
    best = sorted(relevant.values(), reverse=True)[:k]
    ideal = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(best))
    reciprocal = next((1 / (i + 1) for i, grade in enumerate(grades) if grade > 0), 0.0)
    return {"precision": hits / k, "recall": hits / positives, "mrr": reciprocal, "ndcg": dcg / ideal}


def token_f1(prediction: str, reference: str) -> float:
    pred, gold = Counter(tokenize(prediction)), Counter(tokenize(reference))
    length = pred.total() + gold.total()
    return 2 * (pred & gold).total() / length if length else 1.0


def make_sample(settings: Settings, responses: list[dict], examples: list[Example]) -> dict:
    """Compute offline measures and optionally invoke the separately provisioned judge."""
    rows = []
    for response, example in zip(responses, examples, strict=True):
        rows.append(
            {
                "question_id": example.id,
                "reference_token_f1": token_f1(
                    "" if response["abstained"] else response["answer"], example.reference
                )
                if example.reference
                else None,
                "citation_validity": response["audit"]["citation_validity"],
                "unsupported_claims": response["audit"]["unsupported_claims"],
                "abstained": response["abstained"],
            }
        )
    result = {
        "offline": {
            key: mean(row[key] for row in rows)
            for key in ("reference_token_f1", "citation_validity", "unsupported_claims", "abstained")
        },
        "rows": rows,
        "ragas": None,
        "judge_status": "disabled",
    }
    if settings.judge_provider != "disabled":
        result["ragas"] = ragas_evaluate(settings, responses, examples)
        result["judge_status"] = "completed"
    return result


def ragas_evaluate(settings: Settings, responses: list[dict], examples: list[Example]) -> dict:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    url = settings.judge_url.rstrip("/")
    if settings.judge_provider == "ollama":
        from langchain_ollama import ChatOllama, OllamaEmbeddings

        chat = ChatOllama(
            model=settings.judge_model,
            base_url=url,
            temperature=0,
            client_kwargs={"timeout": settings.timeout},
        )
        embeddings = OllamaEmbeddings(
            model=settings.judge_embedding_model, base_url=url, client_kwargs={"timeout": settings.timeout}
        )
    else:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        key = settings.judge_api_key.get_secret_value() or "local"
        chat = ChatOpenAI(
            model=settings.judge_model,
            base_url=url,
            api_key=key,
            temperature=0,
            timeout=settings.timeout,
            max_retries=0,
        )
        embeddings = OpenAIEmbeddings(
            model=settings.judge_embedding_model,
            base_url=url,
            api_key=key,
            timeout=settings.timeout,
            max_retries=0,
            check_embedding_ctx_length=False,
        )
    wrapped_llm = LangchainLLMWrapper(chat)
    wrapped_embeddings = LangchainEmbeddingsWrapper(embeddings)
    samples = [
        SingleTurnSample(
            user_input=example.question,
            response=response["answer"],
            retrieved_contexts=[hit["text"] for hit in response["hits"]],
            reference=example.reference,
            reference_contexts=example.reference_contexts or None,
        )
        for response, example in zip(responses, examples, strict=True)
        if not response["abstained"] and response["hits"]
    ]
    general = [Faithfulness(), ResponseRelevancy()]
    reference = [LLMContextPrecisionWithReference(), LLMContextRecall(), AnswerCorrectness()]
    aggregates, coverage = {}, {}
    for metrics, selection in [(general, samples), (reference, [s for s in samples if s.reference])]:
        scores = []
        if selection:
            run = evaluate(
                EvaluationDataset(samples=selection),
                metrics=metrics,
                llm=wrapped_llm,
                embeddings=wrapped_embeddings,
                raise_exceptions=False,
                show_progress=False,
                run_config=RunConfig(max_workers=1, timeout=settings.timeout, max_retries=1),
            )
            scores = run.scores
        for metric in metrics:
            values = [
                float(row[metric.name])
                for row in scores
                if row.get(metric.name) is not None and math.isfinite(row[metric.name])
            ]
            aggregates[metric.name] = mean(values)
            coverage[metric.name] = len(values)
    return {
        "scores": aggregates,
        "scored_queries": coverage,
        "input_queries": len(examples),
        "judge_model": settings.judge_model,
    }
