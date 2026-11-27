# Contributing

Use Linux, WSL2 or Docker with Python 3.12, uv and Node 24. Run commands from the repository root.

```bash
uv sync --locked --extra judge
npm --prefix frontend ci
uv run --no-sync ruff format --check backend scripts tests
uv run --no-sync ruff check backend scripts tests
uv run --no-sync pytest -q -m 'not browser'
npm --prefix frontend run lint
npm --prefix frontend run build
uv run --no-sync playwright install chromium
uv run --no-sync pytest -q -m browser
PYTHONPATH=backend uv run --no-sync python scripts/engine_smoke.py
```

Keep module boundaries clear. Add regression coverage for changes to corpus writes, ranking, citation decisions or API authorization. Use a temporary collection for experiments. Include the dataset, revision, cutoff, configuration, medians and tail latency when reporting an improvement. Keep the SciFact test split held out from tuning. Never commit provider keys, temporary datasets or private source files.

The MIT license covers this repository's source and original demo materials. See [BENCHMARKS.md](BENCHMARKS.md) for third-party dataset attribution and terms.
