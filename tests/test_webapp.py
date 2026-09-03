import httpx
import pytest

from paper_search.api import build_default_app
from paper_search.config import Settings
from paper_search.webapp import locate_web_dist, mount_web_app


@pytest.mark.asyncio
async def test_unknown_api_paths_return_404_json_while_pages_fall_back_to_spa(
    tmp_path,
    monkeypatch,
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text(
        "<!doctype html><html><body>paperread-spa</body></html>", encoding="utf-8"
    )
    runtime_file = tmp_path / "runtime.env"
    runtime_file.touch()
    monkeypatch.setenv("PAPER_SEARCH_WEB_DIST", str(dist))
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(runtime_file))

    app = build_default_app(Settings(data_dir=tmp_path))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        root = await client.get("/")
        deep = await client.get("/some/client/route")
        missing_api = await client.get("/api/v1/nonexistent")

    assert root.status_code == 200
    assert "paperread-spa" in root.text
    assert deep.status_code == 200
    assert missing_api.status_code == 404
    assert missing_api.headers["content-type"].startswith("application/json")


def test_mount_reports_missing_dist(tmp_path, monkeypatch, caplog) -> None:
    import logging

    from fastapi import FastAPI

    import paper_search.webapp as webapp

    absent = tmp_path / "absent"
    monkeypatch.setattr(webapp, "__file__", str(tmp_path / "pkg" / "webapp.py"))
    monkeypatch.setenv("PAPER_SEARCH_WEB_DIST", str(absent))

    assert locate_web_dist() is None

    app = FastAPI()
    with caplog.at_level(logging.WARNING, logger="paper_search.webapp"):
        assert mount_web_app(app) is False
    assert any("API-only mode" in record.message for record in caplog.records)
