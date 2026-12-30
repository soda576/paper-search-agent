"""测试包：在导入应用前隔离模块级默认 app 的数据目录。"""

import os
import tempfile
from pathlib import Path

if not os.environ.get("PAPER_SEARCH_TEST_DATA_DIR"):
    _root = Path(__file__).resolve().parents[1]
    _base = _root / "tmp" / "stage4" / "ui"
    _base.mkdir(parents=True, exist_ok=True)
    os.environ["PAPER_SEARCH_TEST_DATA_DIR"] = tempfile.mkdtemp(
        prefix="default-app-", dir=_base
    )
