import socket
from pathlib import Path

from paper_search.cli import _available_port, _initialize_runtime_file, _parser


def test_cli_defaults_to_local_webui_ports() -> None:
    arguments = _parser().parse_args([])

    assert arguments.host == "127.0.0.1"
    assert arguments.api_port == 8001
    assert arguments.web_port == 5173


def test_available_port_skips_an_occupied_port() -> None:
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]

        assert _available_port("127.0.0.1", port) == port + 1


def test_cli_migrates_legacy_key_file_without_modifying_it(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()
    legacy = tmp_path / "api-key.txt"
    original = "DeepSeek\nlegacy-secret\nbase_url (OpenAI) https://model.example\n"
    legacy.write_text(original, encoding="utf-8")
    runtime_file = root / "data" / "runtime.env"

    _initialize_runtime_file(root, runtime_file)

    assert "SELECTOR_API_KEY=legacy-secret" in runtime_file.read_text(encoding="utf-8")
    assert legacy.read_text(encoding="utf-8") == original
    assert runtime_file.stat().st_mode & 0o777 == 0o600
