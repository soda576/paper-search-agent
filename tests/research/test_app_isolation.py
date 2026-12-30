"""验证默认 app 的导入副作用只落在明确的测试目录。"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_default_app_import_is_isolated(tmp_path):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "src"))),
        PAPER_SEARCH_TEST_DATA_DIR=str(tmp_path / "default-app"),
        PAPER_SEARCH_KEY_FILE=str(tmp_path / "must-not-be-read.env"),
        PYTHONDONTWRITEBYTECODE="1",
    )
    code = """
import os, sqlite3
from pathlib import Path
root = Path(os.environ["PAPER_SEARCH_TEST_DATA_DIR"]).resolve()
connect = sqlite3.connect
opened = []
def guarded(database, *args, **kwargs):
    if database == ":memory:":
        return connect(database, *args, **kwargs)
    path = Path(database).resolve()
    assert path.is_relative_to(root), path
    opened.append(str(path))
    return connect(database, *args, **kwargs)
sqlite3.connect = guarded
from paper_search.api import app
assert (root / "research.sqlite3").is_file()
assert opened
print("默认 app 的所有 SQLite 连接均位于隔离目录；未读取真实配置")
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_default_app_rejects_relative_test_directory(tmp_path):
    env = dict(os.environ)
    env.update(
        PYTHONPATH=os.pathsep.join((str(ROOT), str(ROOT / "src"))),
        PAPER_SEARCH_TEST_DATA_DIR="relative-data",
        PYTHONDONTWRITEBYTECODE="1",
    )
    result = subprocess.run(
        [sys.executable, "-c", "import paper_search.api"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "必须为绝对路径" in result.stderr
    assert not (tmp_path / "relative-data").exists()
