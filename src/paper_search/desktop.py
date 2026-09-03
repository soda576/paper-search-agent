"""Native desktop window for the local paper search workbench.

Starts the FastAPI backend (which also serves the built WebUI) on a free
localhost port, then opens it inside an OS-native webview window. Data and the
runtime configuration stay under the repository in development and under the
OS application-support directory in packaged builds.

Saving settings from the WebUI rewrites ``data/runtime.env``; a watcher thread
notices the change and rebuilds the in-process server on the same port, so new
model credentials take effect without reopening the window.
"""

import argparse
import os
import socket
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import uvicorn

WINDOW_TITLE = "学术鸮 · 智能论文检索"
RELOAD_GRACE_SECONDS = 8.0


def _packaged() -> bool:
    return bool(getattr(sys, "frozen", False))


def _default_data_root() -> Path:
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif os.name == "nt":
        base = Path(os.getenv("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "PaperRead"
    # 目录名保持 ASCII 且固定：改名后老安装的知识库与密钥才不会失联
    return base / "paper-search"


def _resolve_data_root() -> Path:
    if not _packaged():
        repo_root = Path(__file__).resolve().parents[2]
        if (repo_root / "pyproject.toml").is_file():
            return repo_root
    return _default_data_root()


def _prepare_data_root(root: Path) -> Path:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    runtime_file = data_dir / "runtime.env"
    if not runtime_file.exists():
        runtime_file.touch(mode=0o600)
    runtime_file.chmod(0o600)
    os.environ.setdefault("PAPER_SEARCH_KEY_FILE", str(runtime_file))
    return root


def _free_port(preferred: int) -> int:
    for port in range(preferred, preferred + 40):
        with socket.socket() as candidate:
            try:
                candidate.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No available port found from {preferred} to {preferred + 39}")


def _build_app():
    from paper_search.api import build_default_app

    return build_default_app()


def _start_server(port: int) -> uvicorn.Server:
    server = uvicorn.Server(
        uvicorn.Config(
            _build_app(),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    threading.Thread(target=server.run, daemon=True).start()
    return server


def _wait_until_ready(server: uvicorn.Server, port: int, timeout_seconds: float = 30) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if server.started:
            with socket.socket() as client:
                client.settimeout(0.3)
                if client.connect_ex(("127.0.0.1", port)) == 0:
                    return True
        time.sleep(0.1)
    return False


def _port_is_free(port: int) -> bool:
    with socket.socket() as candidate:
        candidate.settimeout(0.2)
        return candidate.connect_ex(("127.0.0.1", port)) != 0


def _wait_for_port_release(port: int, timeout_seconds: float = RELOAD_GRACE_SECONDS) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _port_is_free(port):
            return True
        time.sleep(0.15)
    return False


def watch_runtime_file(
    path: Path,
    on_change: Callable[[], None],
    stop: threading.Event,
    interval_seconds: float = 0.4,
) -> None:
    """Invoke ``on_change`` whenever the file's mtime changes, until ``stop``."""
    try:
        last = path.stat().st_mtime_ns
    except OSError:
        last = None
    while not stop.wait(interval_seconds):
        try:
            current = path.stat().st_mtime_ns
        except OSError:
            continue
        if current == last:
            continue
        last = current
        on_change()


class ServerManager:
    """Owns the in-process uvicorn server and can rebuild it in place."""

    def __init__(self, port: int) -> None:
        self.port = port
        self._server: uvicorn.Server | None = None
        self._lock = threading.Lock()

    def start(self) -> None:
        server = _start_server(self.port)
        if not _wait_until_ready(server, self.port):
            server.should_exit = True
            raise RuntimeError("API 服务启动超时")
        self._server = server

    def reload(self) -> None:
        """Restart the server so freshly saved settings take effect."""
        with self._lock:
            if self._server is not None:
                self._server.should_exit = True
            _wait_for_port_release(self.port)
            self.start()

    def stop(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.should_exit = True
                self._server = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="paper-search-desktop",
        description="在桌面窗口中运行智能论文检索工作台",
    )
    parser.add_argument("--port", type=int, default=8642, help="首选本地端口，被占用时自动顺延")
    arguments = parser.parse_args(argv)

    root = _prepare_data_root(_resolve_data_root())
    os.chdir(root)

    from paper_search.webapp import locate_web_dist

    if locate_web_dist() is None:
        print(
            "未找到 WebUI 构建产物（web/dist）。请先在 web 目录运行 npm run build，"
            "或使用 scripts/build_mac_app.sh 打包的桌面版。",
            file=sys.stderr,
        )
        return 2

    runtime_file = Path(os.environ["PAPER_SEARCH_KEY_FILE"])
    port = _free_port(arguments.port)
    manager = ServerManager(port)
    try:
        manager.start()
    except Exception as error:  # noqa: BLE001 - 启动失败需要友好提示
        print(f"API 服务启动失败：{error}", file=sys.stderr)
        return 1

    stop_watcher = threading.Event()

    def reload_on_settings_change() -> None:
        print("检测到设置更新，正在重载后端服务…")
        try:
            manager.reload()
            print("后端已应用新配置。")
        except Exception as error:  # noqa: BLE001 - 重载失败保留旧进程日志
            print(f"后端重载失败：{error}", file=sys.stderr)

    watcher = threading.Thread(
        target=watch_runtime_file,
        args=(runtime_file, reload_on_settings_change, stop_watcher),
        daemon=True,
    )
    watcher.start()

    url = f"http://127.0.0.1:{port}/"
    print(f"学术鸮桌面版已启动：{url}")
    print(f"本地数据目录：{root}")
    try:
        import webview

        webview.create_window(WINDOW_TITLE, url, width=1320, height=860, min_size=(980, 640))
        webview.start()
    except ImportError:
        import webbrowser

        print("未安装 pywebview，已在默认浏览器打开。可运行 uv sync --extra desktop 启用桌面窗口。")
        webbrowser.open(url)
        try:
            while not stop_watcher.is_set():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    finally:
        stop_watcher.set()
        manager.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
