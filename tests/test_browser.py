"""End-to-end tests against the served React build and a real FastAPI lifespan."""

import os
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import uvicorn
from playwright.sync_api import expect

from conftest import FixtureModels
from rag_engine.api import create_app
from rag_engine.config import Settings
from rag_engine.engine import Engine

pytestmark = pytest.mark.browser


@pytest.fixture(scope="session")
def browser_type_launch_args(browser_type_launch_args):
    executable = os.getenv("RAG_TEST_CHROMIUM")
    return {**browser_type_launch_args, **({"executable_path": executable} if executable else {})}


@pytest.fixture(scope="session")
def web_server():
    from socket import socket

    index = Path("frontend/dist/index.html")
    assert index.exists(), "Run npm --prefix frontend run build before the browser tests."
    with TemporaryDirectory() as directory, socket() as bound:
        bound.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{bound.getsockname()[1]}"
        settings = Settings(data_dir=Path(directory), rate_per_minute=120)
        app = (
            create_app(settings)
            if os.getenv("RAG_TEST_REAL_MODELS") == "1"
            else create_app(settings, engine_factory=lambda s: Engine(s, FixtureModels()))
        )
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
        worker = threading.Thread(target=server.run, kwargs={"sockets": [bound]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 45
            while worker.is_alive() and not server.started and time.monotonic() < deadline:
                time.sleep(0.05)
            assert server.started, "The browser test service did not start."
            yield url
        finally:
            server.should_exit = True
            worker.join(timeout=8)


def test_question_to_source_and_reports(page, web_server):
    page.set_viewport_size({"width": 1440, "height": 920})
    page.goto(web_server)
    expect(page.get_by_role("heading", name="Overview")).to_be_visible()
    expect(page.get_by_text("API online")).to_be_visible()
    expect(page.get_by_label("Chart metric")).to_be_visible()
    captures = os.getenv("RAG_TEST_CAPTURE_DIR")
    if captures:
        page.screenshot(path=Path(captures) / "overview.png", full_page=True)
    page.get_by_role("button", name="How long are daily database snapshots retained?").click()
    expect(page.get_by_role("heading", name="Intelligent Search")).to_be_visible()
    page.get_by_label("Strategy", exact=True).select_option("bm25")
    page.get_by_text("Rerank", exact=True).uncheck()
    page.get_by_role("button", name="Search documents").click()
    expect(page.get_by_role("heading", name="Grounded answer")).to_be_visible()
    expect(
        page.get_by_text("Daily database snapshots are retained for 35 days.", exact=False).first
    ).to_be_visible()
    page.get_by_role("button", name="Open source 1").click()
    expect(page.locator("details[open]")).to_have_count(1)
    if captures:
        page.screenshot(path=Path(captures) / "search.png", full_page=True)
    page.get_by_role("link", name="Retrieval Comparison").click()
    page.get_by_label("Query to compare").fill("How long are daily database snapshots retained?")
    page.get_by_role("button", name="Compare strategies").click()
    expect(page.get_by_role("heading", name="Hybrid + rerank")).to_be_visible()
    page.get_by_role("link", name="Benchmark Reports").click()
    expect(page.get_by_role("heading", name="Accuracy and answer checks")).to_be_visible()
    with page.expect_download() as download:
        page.get_by_role("button", name="CSV", exact=True).click()
    assert download.value.suggested_filename.endswith(".csv")
    page.get_by_role("link", name="Evaluation Dashboard").click()
    expect(page.get_by_role("heading", name="Ragas judge results")).to_be_visible()
    page.get_by_role("link", name="Document Manager").click()
    expect(page.get_by_text("backup-policy.md")).to_be_visible()


def test_mobile_navigation_and_theme(page, web_server):
    page.set_viewport_size({"width": 390, "height": 844})
    page.goto(web_server)
    expect(page.get_by_role("heading", name="Overview")).to_be_visible()
    page.get_by_role("button", name="Use dark mode").click()
    expect(page.locator("html")).to_have_class("dark")
    page.get_by_role("button", name="Open navigation").click()
    page.get_by_role("link", name="System Settings").click()
    expect(page.get_by_role("heading", name="System Settings")).to_be_visible()
    page.get_by_role("button", name="Save defaults").click()
    expect(page.get_by_role("button", name="Defaults saved")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
