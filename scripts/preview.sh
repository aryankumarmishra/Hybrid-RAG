#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=backend
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HF_HUB_DISABLE_XET=1
exec .venv/bin/uvicorn rag_engine.main:app --host 0.0.0.0 --port "${PORT:-4173}" --no-access-log
