import socket
import threading
import time
from pathlib import Path

import httpx
import pytest

from paper_search.desktop import ServerManager, watch_runtime_file


def _free_port() -> int:
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        return int(candidate.getsockname()[1])


def test_watch_runtime_file_triggers_once_per_change(tmp_path: Path) -> None:
    target = tmp_path / "runtime.env"
    target.write_text("A=1\n", encoding="utf-8")

    fired = threading.Event()
    stop = threading.Event()
    watcher = threading.Thread(
        target=watch_runtime_file,
        args=(target, fired.set, stop, 0.02),
        daemon=True,
    )
    watcher.start()
    try:
        assert not fired.wait(0.15), "unchanged file must not trigger"
        time.sleep(0.05)
        target.write_text("A=2\n", encoding="utf-8")
        assert fired.wait(2.0), "mtime change must trigger the callback"
    finally:
        stop.set()
        watcher.join(timeout=2)


@pytest.mark.asyncio
async def test_server_manager_reload_applies_fresh_runtime_config(
    tmp_path: Path,
    monkeypatch,
) -> None:
    runtime_file = tmp_path / "runtime.env"
    runtime_file.write_text(
        "\n".join(
            (
                "SELECTOR_BASE_URL=http://127.0.0.1:9/v1",
                "SELECTOR_API_KEY=dummy-key",
                "SELECTOR_MODEL=before-reload",
            )
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("PAPER_SEARCH_KEY_FILE", str(runtime_file))
    monkeypatch.chdir(tmp_path)

    port = _free_port()
    manager = ServerManager(port)
    manager.start()
    try:
        first = await httpx.AsyncClient().get(f"http://127.0.0.1:{port}/health")
        assert first.status_code == 200
        assert first.json() == {"status": "ok"}

        runtime_file.write_text(
            "\n".join(
                (
                    "SELECTOR_BASE_URL=http://127.0.0.1:9/v1",
                    "SELECTOR_API_KEY=dummy-key",
                    "SELECTOR_MODEL=after-reload",
                )
            ),
            encoding="utf-8",
        )
        manager.reload()

        second = await httpx.AsyncClient().get(f"http://127.0.0.1:{port}/health")
        assert second.status_code == 200
        assert second.json() == {"status": "ok"}
    finally:
        manager.stop()
