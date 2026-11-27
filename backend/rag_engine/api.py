import asyncio
import hashlib
import hmac
import json
import re
from collections import OrderedDict, deque
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from time import monotonic, perf_counter
from uuid import UUID, uuid4

import structlog
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from .benchmark import STRATEGIES, benchmark, index_fingerprint, load_examples, save_report
from .config import Settings
from .engine import Engine, MissingDocument, Mode
from .evaluation import make_sample, mean
from .generation import answer
from .ingest import InvalidDocument, clean, validate_name
from .jobs import BusyError, Jobs, QueryGate
from .storage import utc_now

logger = structlog.get_logger()
API = "/api/v1"
REPORT_STEM = re.compile(r"[a-z0-9-]{1,64}")
bearer = HTTPBearer(auto_error=False)


class Query(BaseModel):
    query: str = Field(min_length=2, max_length=600)
    mode: Mode = "hybrid"
    top_k: int = Field(5, ge=1, le=40)
    rerank: bool = False

    @field_validator("query")
    @classmethod
    def sanitize(cls, value: str) -> str:
        value = clean(value)
        if len(value) < 2 or len(value) > 600:
            raise ValueError("Enter a question between 2 and 600 characters.")
        return value


class ChunkSettings(BaseModel):
    chunk_words: int | None = Field(None, ge=4, le=250)
    overlap: int | None = Field(None, ge=0, le=100)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap is not None and self.chunk_words is not None and self.overlap >= self.chunk_words:
            raise ValueError("Overlap must be smaller than chunk size.")
        return self


class RunRequest(BaseModel):
    top_k: int = Field(5, ge=1, le=40)
    judge: bool = False


class SlidingLimit:
    def __init__(self, limit: int):
        self.limit = limit
        self.max_clients = 2048
        self.clients: OrderedDict[str, deque] = OrderedDict()

    def accept(self, client: str, now: float) -> bool:
        if client not in self.clients and len(self.clients) >= self.max_clients:
            first = next(iter(self.clients))
            if self.clients[first] and now - self.clients[first][-1] < 60:
                return False
            self.clients.popitem(last=False)
        samples = self.clients.setdefault(client, deque())
        while samples and now - samples[0] >= 60:
            samples.popleft()
        if len(samples) >= self.limit:
            return False
        samples.append(now)
        self.clients.move_to_end(client)
        return True


class BodyLimit:
    def __init__(self, app: ASGIApp, settings: Settings):
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] != "POST" or not scope["path"].startswith(API):
            return await self.app(scope, receive, send)
        upload = scope["path"] == f"{API}/documents"
        headers = dict(scope["headers"])
        maximum = self.settings.max_upload_bytes + 65536 if upload else 32768
        if upload:
            if self.settings.public_demo:
                return await JSONResponse({"detail": "The public library is read-only."}, 403)(
                    scope, receive, send
                )
            value = headers.get(b"authorization", b"")
            scheme, _, token = value.partition(b" ")
            key = self.settings.admin_key.get_secret_value().encode()
            if scheme.lower() != b"bearer" or not hmac.compare_digest(token, key):
                response = JSONResponse(
                    {"detail": "A valid workspace key is required."},
                    401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                return await response(scope, receive, send)
        if b"content-length" in headers:
            try:
                length = int(headers[b"content-length"])
            except ValueError:
                return await JSONResponse({"detail": "Invalid Content-Length."}, 400)(scope, receive, send)
            if not 0 <= length <= maximum:
                return await JSONResponse({"detail": "Request body exceeds the limit."}, 413)(
                    scope, receive, send
                )

        total = 0

        async def capped_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > maximum:
                raise HTTPException(413, "Request body exceeds the configured limit.")
            return message

        return await self.app(scope, capped_receive, send)


def create_app(settings: Settings | None = None, engine_factory: Callable = Engine) -> FastAPI:
    settings = settings or Settings()
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ]
    )
    limit = SlidingLimit(settings.rate_per_minute)
    latencies: deque[float] = deque(maxlen=200)
    report_store = settings.data_dir / "runs"
    label_file = settings.demo_dir.parent / "demo-questions.json"
    suggestions_file = settings.demo_dir.parent / "demo-suggestions.json"

    def demo_digests() -> dict[str, str]:
        return {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in settings.demo_dir.glob("*.md")
        }

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = await asyncio.to_thread(engine_factory, settings)
        app.state.engine = engine
        app.state.gate = QueryGate(settings.max_inflight, settings.queue_limit, settings.timeout)
        app.state.jobs = Jobs(settings.queue_limit)
        try:
            if settings.seed_demo:
                await asyncio.to_thread(engine.seed)
            if settings.public_demo:
                allowed = demo_digests()
                if any(allowed.get(doc.name) != doc.digest for doc in engine.documents.values()):
                    raise RuntimeError("Use a dedicated data directory for the read-only demo corpus.")
            app.state.jobs.start()
            yield
        finally:
            await app.state.jobs.close()
            await app.state.gate.close()
            await asyncio.to_thread(engine.close)

    app = FastAPI(title="Hybrid RAG & Evaluation Engine", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_guard(request: Request, call_next):
        request_id = uuid4().hex
        started = perf_counter()
        if request.url.path.startswith(API) and not request.url.path.startswith(f"{API}/health"):
            if not limit.accept(request.client.host if request.client else "unknown", monotonic()):
                return JSONResponse(
                    {"detail": "Request limit reached. Try again shortly."},
                    429,
                    headers={"Retry-After": "60"},
                )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith(API):
            response.headers["Cache-Control"] = "no-store"
            logger.info(
                "request",
                request_id=request_id,
                method=request.method,
                status=response.status_code,
                duration_ms=round((perf_counter() - started) * 1000, 2),
            )
        return response

    app.add_middleware(BodyLimit, settings=settings)

    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type"],
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError):
        return JSONResponse({"detail": [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]}, 422)

    @app.exception_handler(MissingDocument)
    async def missing(_: Request, error: MissingDocument):
        return JSONResponse({"detail": str(error)}, 404)

    @app.exception_handler(InvalidDocument)
    async def invalid(_: Request, error: InvalidDocument):
        return JSONResponse({"detail": str(error)}, 422)

    @app.exception_handler(BusyError)
    async def busy(_: Request, __: BusyError):
        return JSONResponse(
            {"detail": "The work queue is full. Try again shortly."}, 503, headers={"Retry-After": "5"}
        )

    @app.exception_handler(TimeoutError)
    async def timeout(_: Request, __: TimeoutError):
        return JSONResponse({"detail": "The operation took too long."}, 504)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, error: Exception):
        logger.error("unexpected_api_error", error_type=type(error).__name__)
        return JSONResponse({"detail": "The service could not complete the request."}, 500)

    def authorize(credentials: HTTPAuthorizationCredentials | None) -> None:
        expected = settings.admin_key.get_secret_value()
        if (
            not expected
            or not credentials
            or not hmac.compare_digest(credentials.credentials.encode(), expected.encode())
        ):
            raise HTTPException(401, "A valid workspace key is required.", {"WWW-Authenticate": "Bearer"})

    def read_access(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if not settings.public_demo:
            authorize(credentials)

    def write_access(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if settings.public_demo:
            raise HTTPException(403, "The public library is read-only.")
        authorize(credentials)

    def validate_k(top_k: int) -> None:
        if top_k > settings.max_top_k:
            raise HTTPException(422, f"Top K must be at most {settings.max_top_k}.")

    def paths() -> dict[str, Path]:
        return {
            path.stem: path
            for directory in (
                [settings.report_dir] if settings.public_demo else [settings.report_dir, report_store]
            )
            for path in directory.glob("*.json")
            if REPORT_STEM.fullmatch(path.stem)
        }

    def load_result(stem: str) -> dict:
        path = paths().get(stem)
        if not path:
            raise HTTPException(404, "Report could not be found.")
        return json.loads(path.read_text())

    def reports_index() -> list[dict]:
        output = []
        for stem, path in paths().items():
            result = json.loads(path.read_text())
            if "strategies" in result:
                output.append(
                    {key: result[key] for key in ("dataset", "queries", "top_k", "created_at", "unit")}
                    | {"id": stem, "type": "benchmark"}
                )
            elif "offline" in result:
                output.append(
                    {
                        "id": stem,
                        "dataset": result.get("dataset", "Ops handbook"),
                        "queries": len(result["rows"]),
                        "created_at": result.get("created_at"),
                        "type": "evaluation",
                        "judge_status": result["judge_status"],
                    }
                )
        return sorted(output, key=lambda item: item["created_at"] or "", reverse=True)

    @app.get("/healthz", include_in_schema=False)
    @app.get(f"{API}/health/live", tags=["Health"])
    async def live():
        return {"status": "ok"}

    @app.get(f"{API}/health/ready", tags=["Health"])
    async def ready(request: Request):
        engine = request.app.state.engine

        def check():
            with engine.lock:
                return engine.vectors.ready() or not engine.documents

        if not await request.app.state.gate.run(check):
            raise HTTPException(503, "The vector index is unavailable.")
        return {"status": "ready"}

    @app.get(f"{API}/settings", tags=["System"], dependencies=[Depends(read_access)])
    async def config():
        return {
            "public_demo": settings.public_demo,
            "provider": settings.provider,
            "model": settings.llm_model,
            "judge": settings.judge_provider,
            "embedding_model": settings.embed_model,
            "rerank_model": settings.rerank_model,
            "device": settings.device,
            "chunk_words": settings.chunk_words,
            "chunk_overlap": settings.chunk_overlap,
            "max_top_k": settings.max_top_k,
            "max_upload_bytes": settings.max_upload_bytes,
            "max_documents": settings.max_documents,
            "max_chunks": settings.max_chunks,
            "rate_per_minute": settings.rate_per_minute,
            "candidate_limit": settings.candidates,
            "vector_store": "Remote Qdrant" if settings.qdrant_url else "Embedded Qdrant",
            "timeout": settings.timeout,
        }

    @app.get(f"{API}/overview", tags=["System"], dependencies=[Depends(read_access)])
    async def overview(request: Request):
        engine = request.app.state.engine

        def counts():
            with engine.lock:
                return len(engine.documents), len(engine.chunks)

        documents, chunks = await request.app.state.gate.run(counts)
        reports = reports_index()
        return {
            "documents": documents,
            "chunks": chunks,
            "live_latency_ms": mean(latencies),
            "live_samples": len(latencies),
            "reports": reports[:8],
            "suggestions": json.loads(suggestions_file.read_text()) if suggestions_file.exists() else [],
        }

    @app.get(f"{API}/documents", tags=["Documents"], dependencies=[Depends(read_access)])
    async def documents(request: Request):
        engine = request.app.state.engine

        def list_docs():
            with engine.lock:
                return [asdict(doc) for doc in engine.documents.values()]

        return await request.app.state.gate.run(list_docs)

    @app.post(f"{API}/documents", tags=["Documents"], status_code=202, dependencies=[Depends(write_access)])
    async def upload(
        request: Request,
        file: UploadFile = File(),
        chunk_words: int | None = Form(None),
        overlap: int | None = Form(None),
    ):
        name = validate_name(file.filename or "")
        data = await file.read(settings.max_upload_bytes + 1)
        await file.close()
        if not data or len(data) > settings.max_upload_bytes:
            raise HTTPException(413, "File is empty or exceeds the upload limit.")
        return asdict(
            request.app.state.jobs.submit(
                "ingest", partial(request.app.state.engine.ingest, [(name, data)], chunk_words, overlap)
            )
        )

    @app.post(
        f"{API}/documents/{{document_id}}/reindex",
        tags=["Documents"],
        status_code=202,
        dependencies=[Depends(write_access)],
    )
    async def reindex(request: Request, document_id: UUID, body: ChunkSettings):
        return asdict(
            request.app.state.jobs.submit(
                "reindex",
                partial(request.app.state.engine.reindex, str(document_id), body.chunk_words, body.overlap),
            )
        )

    @app.delete(
        f"{API}/documents/{{document_id}}",
        tags=["Documents"],
        status_code=202,
        dependencies=[Depends(write_access)],
    )
    async def delete(request: Request, document_id: UUID):
        return asdict(
            request.app.state.jobs.submit(
                "delete", partial(request.app.state.engine.delete, str(document_id))
            )
        )

    @app.get(f"{API}/sources/{{chunk_id}}", tags=["Documents"], dependencies=[Depends(read_access)])
    async def source(request: Request, chunk_id: UUID):
        engine = request.app.state.engine

        def find():
            with engine.lock:
                result = engine.chunks.get(str(chunk_id))
                if result is None:
                    raise MissingDocument("Source passage could not be found.")
                return asdict(result)

        return await request.app.state.gate.run(find)

    async def retrieve(request: Request, body: Query) -> dict:
        validate_k(body.top_k)
        if request.app.state.jobs.active and request.app.state.jobs.queue.qsize() > 0:
            raise BusyError
        result = await request.app.state.gate.run(
            request.app.state.engine.search, body.query, body.mode, body.top_k, body.rerank
        )
        latencies.append(result["latency_ms"])
        return result

    @app.post(f"{API}/search", tags=["Search"], dependencies=[Depends(read_access)])
    async def search(request: Request, body: Query):
        return await retrieve(request, body)

    @app.post(f"{API}/compare", tags=["Search"], dependencies=[Depends(read_access)])
    async def compare(request: Request, body: Query):
        validate_k(body.top_k)

        def all_modes():
            engine = request.app.state.engine
            with engine.lock:
                return [
                    {"strategy": key, "label": title, **engine.search(body.query, mode, body.top_k, rerank)}
                    for key, title, mode, rerank in STRATEGIES
                ]

        return await request.app.state.gate.run(all_modes)

    @app.post(f"{API}/answer", tags=["Search"], dependencies=[Depends(read_access)])
    async def generate(request: Request, body: Query):
        start = perf_counter()
        result = await retrieve(request, body)
        generated = await request.app.state.gate.run(answer, result, settings)
        return {**generated, "e2e_ms": (perf_counter() - start) * 1000}

    @app.post(f"{API}/answer/stream", tags=["Search"], dependencies=[Depends(read_access)])
    async def stream(request: Request, body: Query):
        validate_k(body.top_k)

        def event(stage, data):
            return f"event: {stage}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"

        async def events():
            start = perf_counter()
            yield event("status", {"stage": "retrieving"})
            try:
                result = await retrieve(request, body)
                yield event("status", {"stage": "validating", "passages": len(result["hits"])})
                generated = await request.app.state.gate.run(answer, result, settings)
                for claim in generated["claims"]:
                    yield event("claim", claim)
                yield event("result", {**generated, "e2e_ms": (perf_counter() - start) * 1000})
            except BusyError:
                yield event("failure", {"detail": "The service is busy. Try again shortly."})
            except TimeoutError:
                yield event("failure", {"detail": "The operation took too long."})
            except Exception as error:
                logger.error("answer_stream_failed", error_type=type(error).__name__)
                yield event("failure", {"detail": "Answer generation could not complete."})

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    @app.get(f"{API}/reports", tags=["Evaluation"], dependencies=[Depends(read_access)])
    async def reports():
        return reports_index()

    @app.get(f"{API}/reports/{{report_id}}", tags=["Evaluation"], dependencies=[Depends(read_access)])
    async def report(report_id: str):
        return load_result(report_id)

    @app.get(
        f"{API}/reports/{{report_id}}/download/{{ext}}",
        tags=["Evaluation"],
        dependencies=[Depends(read_access)],
    )
    async def download(report_id: str, ext: str):
        path = paths().get(report_id)
        if not path or ext not in {"csv", "json"} or not path.with_suffix(f".{ext}").exists():
            raise HTTPException(404, "Report file could not be found.")
        return FileResponse(
            path.with_suffix(f".{ext}"),
            filename=f"{report_id}.{ext}",
            media_type="text/csv" if ext == "csv" else "application/json",
        )

    def queue_experiment(request: Request, body: RunRequest, kind: str) -> dict:
        validate_k(body.top_k)
        if body.judge and settings.judge_provider == "disabled":
            raise HTTPException(422, "Configure a Ragas judge before running this operation.")
        if not label_file.exists():
            raise HTTPException(409, "The labeled demo dataset is unavailable.")
        engine = request.app.state.engine
        examples = load_examples(label_file)

        def run():
            with engine.lock:
                indexed = {f"{c.name}#{c.ordinal}" for c in engine.chunks.values()}
                active = {doc.name: doc.digest for doc in engine.documents.values()}
                if active != demo_digests() or any(
                    key not in indexed for example in examples for key in example.relevant
                ):
                    raise InvalidDocument("The active corpus no longer matches the labeled ops handbook.")
                if kind == "benchmark":
                    result = benchmark(
                        engine, examples, body.top_k, "ops-handbook", "passage", run_judge=body.judge
                    )
                    save_report(result, report_store)
                else:
                    responses = [
                        answer(engine.search(e.question, "hybrid", body.top_k, True), settings)
                        for e in examples
                    ]
                    selected = (
                        settings if body.judge else settings.model_copy(update={"judge_provider": "disabled"})
                    )
                    result = {
                        **make_sample(selected, responses, examples),
                        "id": uuid4().hex[:12],
                        "dataset": "ops-handbook",
                        "created_at": utc_now(),
                        "index_sha256": index_fingerprint(engine),
                    }
                    report_store.mkdir(parents=True, exist_ok=True)
                    target = report_store / f"{result['id']}.json"
                    pending = target.with_suffix(".tmp")
                    pending.write_text(json.dumps(result, allow_nan=False))
                    pending.replace(target)
                return {"report_id": result["id"]}

        return asdict(request.app.state.jobs.submit(kind, run))

    @app.post(f"{API}/benchmarks", tags=["Evaluation"], status_code=202, dependencies=[Depends(write_access)])
    async def run_benchmark(request: Request, body: RunRequest):
        return queue_experiment(request, body, "benchmark")

    @app.post(
        f"{API}/evaluations", tags=["Evaluation"], status_code=202, dependencies=[Depends(write_access)]
    )
    async def run_evaluation(request: Request, body: RunRequest):
        return queue_experiment(request, body, "evaluation")

    @app.get(f"{API}/jobs/{{job_id}}", tags=["Jobs"], dependencies=[Depends(write_access)])
    async def job(request: Request, job_id: str):
        result = request.app.state.jobs.items.get(job_id)
        if result is None:
            raise HTTPException(404, "Job could not be found.")
        return asdict(result)

    index = settings.static_dir / "index.html"
    if index.exists():
        assets = settings.static_dir / "assets"
        if assets.is_dir():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")

        @app.get("/", include_in_schema=False)
        async def frontend():
            return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return app
