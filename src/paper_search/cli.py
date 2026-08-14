import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from paper_search.runtime_config import RuntimeConfigStore


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _available_port(host: str, preferred: int) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket() as candidate:
            try:
                candidate.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"No available port found from {preferred} to {preferred + 19}")


def _wait_for_port(host: str, port: int, timeout_seconds: float = 30) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        with socket.socket() as client:
            client.settimeout(0.2)
            if client.connect_ex((host, port)) == 0:
                return True
        time.sleep(0.1)
    return False


def _initialize_runtime_file(root: Path, runtime_file: Path) -> None:
    if runtime_file.is_file() and runtime_file.stat().st_size:
        return
    for directory in (root, *root.parents):
        legacy = directory / "api-key.txt"
        if legacy.is_file():
            RuntimeConfigStore(runtime_file).initialize_from(legacy)
            return
    runtime_file.parent.mkdir(parents=True, exist_ok=True)
    runtime_file.touch(exist_ok=True, mode=0o600)
    runtime_file.chmod(0o600)


def _start(command: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)


def _stop(process: subprocess.Popen[bytes] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except (AttributeError, ProcessLookupError):
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (AttributeError, ProcessLookupError):
            process.kill()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper-search",
        description="启动智能论文检索 API 与 WebUI",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--api-port", type=int, default=8001)
    parser.add_argument("--web-port", type=int, default=5173)
    parser.add_argument("--no-browser", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    root = _project_root()
    web_root = root / "web"
    npm = shutil.which("npm")
    if npm is None:
        print("未找到 npm，请先安装 Node.js 20+。", file=sys.stderr)
        return 2
    if not (web_root / "node_modules").is_dir():
        print("首次启动：正在安装 WebUI 依赖…")
        result = subprocess.run([npm, "ci"], cwd=web_root, check=False)
        if result.returncode:
            return result.returncode

    api_port = _available_port(arguments.host, arguments.api_port)
    web_port = _available_port(arguments.host, arguments.web_port)
    runtime_file = root / "data" / "runtime.env"
    _initialize_runtime_file(root, runtime_file)

    environment = os.environ.copy()
    environment["PAPER_SEARCH_KEY_FILE"] = str(runtime_file)
    web_environment = environment | {
        "VITE_PROXY_TARGET": f"http://{arguments.host}:{api_port}"
    }
    backend_command = [
        sys.executable,
        "-m",
        "uvicorn",
        "paper_search.api:app",
        "--host",
        arguments.host,
        "--port",
        str(api_port),
    ]
    frontend_command = [
        npm,
        "run",
        "dev",
        "--",
        "--host",
        arguments.host,
        "--port",
        str(web_port),
    ]

    stopping = False

    def request_stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    previous_sigterm = signal.signal(signal.SIGTERM, request_stop)
    backend: subprocess.Popen[bytes] | None = None
    frontend: subprocess.Popen[bytes] | None = None
    try:
        backend = _start(backend_command, cwd=root, env=environment)
        frontend = _start(frontend_command, cwd=web_root, env=web_environment)
        url = f"http://{arguments.host}:{web_port}/"
        print(f"\n论文检索工作台已启动：{url}")
        print(f"API：http://{arguments.host}:{api_port}/  ·  按 Ctrl+C 停止")
        if (api_port, web_port) != (arguments.api_port, arguments.web_port):
            print("默认端口被占用，已自动选择空闲端口。")
        if _wait_for_port(arguments.host, web_port) and not arguments.no_browser:
            webbrowser.open(url)

        last_mtime = runtime_file.stat().st_mtime_ns
        while not stopping:
            time.sleep(0.4)
            if frontend.poll() is not None:
                return frontend.returncode or 1
            if backend.poll() is not None:
                return backend.returncode or 1
            current_mtime = runtime_file.stat().st_mtime_ns
            if current_mtime != last_mtime:
                last_mtime = current_mtime
                print("检测到设置更新，正在重新加载 API…")
                _stop(backend)
                backend = _start(backend_command, cwd=root, env=environment)
        return 0
    finally:
        print("\n正在停止论文检索工作台…")
        _stop(frontend)
        _stop(backend)
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
