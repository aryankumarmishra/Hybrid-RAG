import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .benchmark import benchmark, load_examples, measure_embeddings, save_report
from .config import Settings
from .engine import Engine
from .evaluation import make_sample
from .generation import answer
from .storage import utc_now


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the benchmark or evaluation independently of FastAPI.")
    parser.add_argument("action", choices=["benchmark", "evaluate"])
    parser.add_argument("--corpus", type=Path, default=Path("data/demo"))
    parser.add_argument("--questions", type=Path, default=Path("data/demo-questions.json"))
    parser.add_argument("--name", default="ops-handbook")
    parser.add_argument("--unit", choices=["document", "passage"], default="passage")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--no-generation", action="store_true")
    parser.add_argument("--judge", action="store_true")
    parser.add_argument("--optimization", action="store_true")
    args = parser.parse_args()
    examples = load_examples(args.questions)
    settings = Settings()
    if args.judge and settings.judge_provider == "disabled":
        parser.error("--judge requires RAG_JUDGE_PROVIDER and its model settings")
    if args.action == "evaluate" and not args.judge:
        settings = settings.model_copy(update={"judge_provider": "disabled"})
    if not 1 <= args.top_k <= settings.max_top_k:
        parser.error("--top-k exceeds the configured limit")
    files = [(p.name, p.read_bytes()) for p in sorted(args.corpus.iterdir()) if p.is_file()]
    if not files:
        parser.error("the corpus directory is empty")
    with TemporaryDirectory() as folder:
        # Experiments never write to the serving collection.
        settings = settings.model_copy(
            update={"data_dir": Path(folder), "qdrant_url": "", "seed_demo": False}
        )
        engine = Engine(settings)
        try:
            engine.ingest(files)
            if args.action == "benchmark":
                optimization = measure_embeddings(engine) if args.optimization else None
                report = benchmark(
                    engine,
                    examples,
                    args.top_k,
                    args.name,
                    args.unit,
                    run_judge=args.judge,
                    run_generation=not args.no_generation,
                    optimization=optimization,
                )
                for path in save_report(report, args.output, args.name):
                    print(path)
            else:
                responses = [
                    answer(engine.search(e.question, "hybrid", args.top_k, True), settings) for e in examples
                ]
                result = {
                    **make_sample(settings, responses, examples),
                    "dataset": args.name,
                    "created_at": utc_now(),
                }
                args.output.mkdir(parents=True, exist_ok=True)
                path = args.output / f"{args.name}-evaluation.json"
                path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
                print(path)
        finally:
            engine.close()


if __name__ == "__main__":
    main()
