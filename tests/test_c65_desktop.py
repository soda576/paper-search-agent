import os
import socket
import subprocess
import sys
from pathlib import Path

from paper_search import desktop


def test_explicit_root_overrides_inherited_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv('PAPER_SEARCH_KEY_FILE', '/must/not/read/runtime.env')
    desktop._prepare_data_root(tmp_path)
    assert Path(os.environ['PAPER_SEARCH_KEY_FILE']) == tmp_path / 'data/runtime.env'


def test_desktop_import_builds_only_explicit_data_and_reloads_config(tmp_path):
    code = '''
import os, sys
from pathlib import Path
from paper_search.desktop import _prepare_data_root, _build_app
root = Path(sys.argv[1])
_prepare_data_root(root)
os.chdir(root)
app = _build_app()
import paper_search.api as api
assert api.app is None, 'desktop import created an unused default app'
assert (root / 'data/searches.sqlite3').exists()
assert not (root / 'searches.sqlite3').exists()
'''
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], check=True, env=os.environ.copy())


def test_ollama_only_starts_configured_local_service_and_stops_owned_process(tmp_path, monkeypatch):
    from paper_search.config import Settings

    executable = tmp_path / 'ollama'
    executable.write_text('#!/bin/sh\nexec sleep 30\n')
    executable.chmod(0o755)
    monkeypatch.setenv('PATH', f'{tmp_path}:/bin:/usr/bin')
    monkeypatch.setattr(desktop, '_port_is_free', lambda _: True)
    service = desktop.LocalOllama()
    service.ensure(Settings())
    assert service.process is None
    service.ensure(Settings(research_embedding_base_url='http://127.0.0.1:11434/v1'))
    process = service.process
    assert process is not None and process.poll() is None
    service.stop()
    assert process.poll() is not None
    monkeypatch.setattr(desktop, '_port_is_free', lambda _: False)
    service.ensure(Settings(selector_base_url='http://localhost:11434/v1'))
    assert service.process is None


def test_reload_applies_settings_and_stop_releases_owned_backend(tmp_path, monkeypatch):
    import httpx

    monkeypatch.chdir(tmp_path)
    desktop._prepare_data_root(tmp_path)
    runtime = tmp_path / 'data/runtime.env'

    def configure(model):
        runtime.write_text('SELECTOR_BASE_URL=http://127.0.0.1:9/v1\n'
                           f'SELECTOR_API_KEY=offline-fixture\nSELECTOR_MODEL={model}\n')

    configure('before')
    with socket.socket() as candidate:
        candidate.bind(('127.0.0.1', 0))
        port = candidate.getsockname()[1]
    manager = desktop.ServerManager(port)
    with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False) as client:
        try:
            manager.start()
            assert client.get('/api/v1/settings').json()['selector_model'] == 'before'
            configure('after')
            manager.reload()
            assert client.get('/api/v1/settings').json()['selector_model'] == 'after'
        finally:
            manager.stop()
    assert desktop._port_is_free(port)
