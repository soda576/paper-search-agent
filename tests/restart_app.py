"""重启探针：先隔离默认 app，再用显式 Settings 打开指定副本。"""

import os
from pathlib import Path

from paper_search.api import build_default_app
from paper_search.config import Settings

_target = Path(os.environ["RESTART_PROBE_DATA_DIR"])
if not _target.is_absolute():
    raise ValueError("RESTART_PROBE_DATA_DIR 必须为绝对路径")
app = build_default_app(Settings(data_dir=_target))
