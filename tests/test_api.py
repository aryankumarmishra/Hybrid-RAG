import time

from fastapi.testclient import TestClient
from pydantic import SecretStr

from rag_engine.api import create_app
from rag_engine.config import Settings
from rag_engine.engine import Engine

from conftest import FixtureModels

API = "/api/v1"
AUTH = {"Authorization": "Bearer integration-secret-key-12345"}


def client(tmp_path, **kwargs):
    return TestClient(
        create_app(Settings(data_dir=tmp_path, **kwargs), engine_factory=lambda s: Engine(s, FixtureModels()))
    )


def wait_job(api, job):
    for _ in range(50):
        status = api.get(f"{API}/jobs/{job['id']}", headers=AUTH).json()
        if status.get("status") in {"failed", "completed"}:
            return status
        time.sleep(0.02)
    raise AssertionError("Job did not finish")


def test_public_routes(tmp_path):
    with client(tmp_path) as api:
        assert api.get(f"{API}/health/ready").json()["status"] == "ready"
        assert api.get("/docs").status_code == 200
        assert api.get(f"{API}/overview").json()["documents"] == 8
        data = {"query": "cassette storage", "top_k": 3}
        assert api.post(f"{API}/search", json=data).status_code == 200
        assert len(api.post(f"{API}/compare", json=data).json()) == 4
        assert "event: result" in api.post(f"{API}/answer/stream", json=data).text
        assert api.post(f"{API}/answer", json={"query": "   "}).status_code == 422
        assert api.post(f"{API}/search", json={**data, "top_k": 20}).status_code == 422
        assert api.post(f"{API}/documents", files={"file": ("x.txt", b"content")}).status_code == 403
        assert api.post(f"{API}/evaluations", json={}).status_code == 403
        assert api.get(f"{API}/reports/unknown").status_code == 404


def test_private_document_job_lifecycle(tmp_path):
    with client(
        tmp_path, public_demo=False, admin_key=SecretStr(AUTH["Authorization"][7:]), seed_demo=False
    ) as api:
        assert api.get(f"{API}/documents").status_code == 401
        assert api.post(f"{API}/documents", files={"file": ("x.txt", b"content")}).status_code == 401
        response = api.post(
            f"{API}/documents",
            headers=AUTH,
            files={"file": ("sample.txt", b"Cassette storage requires a sealed polypropylene case.")},
        )
        assert response.status_code == 202
        result = wait_job(api, response.json())
        assert result["status"] == "completed"
        doc = result["result"][0]
        query = {"query": "What case does cassette storage require?", "mode": "hybrid", "top_k": 4}
        answer = api.post(f"{API}/answer", headers=AUTH, json=query).json()
        source = api.get(f"{API}/sources/{answer['claims'][0]['chunk_id']}", headers=AUTH)
        assert source.json()["document_id"] == doc["id"]
        path = f"{API}/documents/{doc['id']}"
        job = api.post(f"{path}/reindex", headers=AUTH, json={"chunk_words": 4, "overlap": 1}).json()
        assert wait_job(api, job)["result"]["chunk_count"] == 2
        assert api.get(f"{API}/sources/{answer['claims'][0]['chunk_id']}", headers=AUTH).status_code == 404
        assert wait_job(api, api.delete(path, headers=AUTH).json())["status"] == "completed"
        assert api.get(f"{API}/documents", headers=AUTH).json() == []


def test_limits(tmp_path):
    with client(tmp_path, rate_per_minute=2, seed_demo=False) as api:
        assert api.post(f"{API}/search", content=b"x" * 33000).status_code == 413
        assert api.get(f"{API}/settings").status_code == 200
        assert api.get(f"{API}/settings").status_code == 200
        assert api.get(f"{API}/settings").status_code == 429
        assert api.get("/healthz").status_code == 200


def test_private_collection_cannot_be_reopened_publicly(tmp_path):
    import pytest

    settings = Settings(data_dir=tmp_path, seed_demo=False)
    engine = Engine(settings, FixtureModels())
    engine.ingest([("internal.txt", b"Private cassette records.")])
    engine.close()
    with pytest.raises(RuntimeError, match="dedicated data directory"), client(tmp_path, seed_demo=False):
        pass
