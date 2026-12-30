"""The production application, bound to a directory chosen for the run.

`paper_search.api:build_default_app` is the product's own application graph, and
it is used unchanged. Only the data directory is redirected, so the acceptance
run never touches `data/searches.sqlite3` or the real research store.

This is a launcher, not a substitute: routing, `JobService`,
`ResearchController`, `ResearchTools` and the configured models are all the
product's.
"""

import os
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import paper_search.config as config  # noqa: E402
from paper_search.api import build_default_app  # noqa: E402

_target = os.environ.get("STAGE3_DATA_DIR")
if _target:
    # `Settings.data_dir` has no environment entry point, and adding one purely
    # for a test would widen the product's configuration surface. The data
    # directory is therefore bound here, before the app is constructed.
    _original_init = config.Settings.__init__

    def _init_with_data_dir(self, *args, **kwargs):
        kwargs.setdefault("data_dir", pathlib.Path(_target))
        _original_init(self, *args, **kwargs)

    config.Settings.__init__ = _init_with_data_dir

app = build_default_app()
