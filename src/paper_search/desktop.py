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
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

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
    os.environ["PAPER_SEARCH_KEY_FILE"] = str(runtime_file.resolve())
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
    # Set before importing api: its module-level app must not open another DB.
    os.environ["PAPER_SEARCH_NO_DEFAULT_APP"] = "1"
    from paper_search.api import build_default_app
    from paper_search.config import Settings

    return build_default_app(Settings.for_runtime(data_dir=Path.cwd() / "data"))


class LocalOllama:
    """Start only an installed, configured local Ollama; own only our child."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None

    def ensure(self, settings) -> None:
        endpoints = [settings.selector_base_url, settings.research_embedding_base_url]
        configured = any(
            (url := urlparse(value or "")).hostname in {"localhost", "127.0.0.1"}
            and url.port == 11434 for value in endpoints
        )
        if not configured or not _port_is_free(11434):
            return
        if self.process is not None and self.process.poll() is None:
            return
        binary = shutil.which("ollama") or next((str(path) for path in [
            Path("/opt/homebrew/bin/ollama"), Path("/usr/local/bin/ollama"),
            Path("/Applications/Ollama.app/Contents/Resources/ollama"),
        ] if path.is_file() and os.access(path, os.X_OK)), None)
        if not binary:
            raise RuntimeError(
                "已配置本地 Ollama，但找不到 ollama。请安装并启动 Ollama，"
                "或在运行设置中改用可用的模型服务；不会自动下载模型。"
            )
        self.process = subprocess.Popen(
            [binary, "serve"], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    def stop(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
            self.process = None


def _startup_error(message: str) -> None:
    print(message, file=sys.stderr)
    if sys.platform == "darwin":
        escaped = message.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        subprocess.run([
            "osascript", "-e", f'display alert "学术鸮启动失败" message "{escaped}"',
        ], check=False)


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
        self.ollama = LocalOllama()

    def start(self) -> None:
        from paper_search.config import Settings

        self.ollama.ensure(Settings.for_runtime())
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
            if not _wait_for_port_release(self.port):
                raise RuntimeError("旧后端尚未退出，请关闭并重新打开学术鸮。")
            self.start()

    def stop(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.should_exit = True
                _wait_for_port_release(self.port)
                self._server = None
            self.ollama.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="paper-search-desktop",
        description="在桌面窗口中运行智能论文检索工作台",
    )
    parser.add_argument("--port", type=int, default=8642, help="首选本地端口，被占用时自动顺延")
    parser.add_argument("--data-root", type=Path, help="数据根目录（其下使用 data/），不导入旧数据")
    arguments = parser.parse_args(argv)

    root = _prepare_data_root((arguments.data_root or _resolve_data_root()).expanduser().resolve())
    os.chdir(root)

    from paper_search.webapp import locate_web_dist

    if locate_web_dist() is None:
        _startup_error(
            "未找到 WebUI 构建产物（web/dist）。请先在 web 目录运行 npm run build，"
            "或使用 scripts/build_mac_app.sh 打包的桌面版。"
        )
        return 2

    runtime_file = Path(os.environ["PAPER_SEARCH_KEY_FILE"])
    port = _free_port(arguments.port)
    manager = ServerManager(port)
    try:
        manager.start()
    except Exception as error:  # noqa: BLE001 - 启动失败需要友好提示
        manager.stop()
        _startup_error(f"API 服务启动失败：{error}。请检查数据目录权限和运行配置后重新打开。")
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

        webview.settings["ALLOW_DOWNLOADS"] = True
        mac = sys.platform == "darwin"
        window = webview.create_window(
            WINDOW_TITLE, url + ("?window=mac" if mac else ""),
            width=1320, height=860, min_size=(980, 640), frameless=mac, easy_drag=False,
        )
        if mac:
            import AppKit

            def blend_titlebar():
                native = window.native
                for button in (
                    AppKit.NSWindowCloseButton,
                    AppKit.NSWindowMiniaturizeButton,
                    AppKit.NSWindowZoomButton,
                ):
                    native.standardWindowButton_(button).setHidden_(False)
                if native.respondsToSelector_("setTitlebarSeparatorStyle:"):
                    native.setTitlebarSeparatorStyle_(AppKit.NSTitlebarSeparatorStyleNone)

            window.events.before_show += blend_titlebar
        webview.start()
    except Exception as error:  # noqa: BLE001 - native startup must explain failure
        _startup_error(f"桌面窗口启动失败：{error}。请使用包含 pywebview/Cocoa 的桌面构建。")
        return 1
    finally:
        stop_watcher.set()
        watcher.join(timeout=RELOAD_GRACE_SECONDS + 1)
        manager.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
