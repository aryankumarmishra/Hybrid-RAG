import asyncio
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

import structlog

from .engine import MissingDocument
from .ingest import InvalidDocument
from .storage import utc_now

logger = structlog.get_logger()


class BusyError(Exception):
    pass


@dataclass(slots=True)
class Job:
    id: str
    kind: str
    created_at: str
    status: str = "queued"
    result: object = None
    error: str | None = None


class Jobs:
    def __init__(self, limit: int):
        self.items: OrderedDict[str, Job] = OrderedDict()
        self.queue: asyncio.Queue = asyncio.Queue(limit)
        self.worker: asyncio.Task | None = None
        self.limit = limit
        self.active = False

    def start(self) -> None:
        self.worker = asyncio.create_task(self._work())

    def submit(self, kind: str, operation: Callable) -> Job:
        if self.queue.full():
            raise BusyError
        while len(self.items) >= 100:
            remove = next(
                (item.id for item in self.items.values() if item.status in {"failed", "completed"}), None
            )
            if remove is None:
                raise BusyError
            del self.items[remove]
        job = Job(uuid4().hex, kind, utc_now())
        self.items[job.id] = job
        self.queue.put_nowait((job, operation))
        return job

    async def _work(self) -> None:
        while True:
            job, operation = await self.queue.get()
            self.active = True
            job.status = "running"
            try:
                job.result = await asyncio.to_thread(operation)
                job.status = "completed"
            except (InvalidDocument, MissingDocument, ValueError) as error:
                job.error = (
                    str(error)
                    if isinstance(error, (InvalidDocument, MissingDocument))
                    else "Invalid job input."
                )
                job.status = "failed"
            except Exception:
                logger.error("background_job_failed", job_id=job.id, kind=job.kind)
                job.error = "The job could not complete. Check service logs and provider setup."
                job.status = "failed"
            finally:
                self.active = False
                self.queue.task_done()

    async def close(self) -> None:
        if self.worker:
            await self.queue.join()
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)


class QueryGate:
    def __init__(self, max_inflight: int, queue_limit: int, timeout: float):
        self.pending: set[asyncio.Task] = set()
        self.semaphore = asyncio.Semaphore(max_inflight)
        self.limit = max_inflight + queue_limit
        self.timeout = timeout

    def _complete(self, task: asyncio.Task) -> None:
        self.pending.discard(task)
        if not task.cancelled():
            task.exception()

    async def run(self, function: Callable, *args: object):
        if len(self.pending) >= self.limit:
            raise BusyError

        async def work():
            async with self.semaphore:
                return await asyncio.to_thread(function, *args)

        task = asyncio.create_task(work())
        self.pending.add(task)
        task.add_done_callback(self._complete)
        # Timed-out requests release their HTTP connection. Work already running keeps its slot.
        return await asyncio.wait_for(asyncio.shield(task), timeout=self.timeout)

    async def close(self) -> None:
        await asyncio.gather(*self.pending, return_exceptions=True)
