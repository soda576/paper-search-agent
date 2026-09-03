"""Serve the built WebUI from the API process (desktop / offline mode)."""

import logging
import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("paper_search.webapp")


def locate_web_dist() -> Path | None:
    candidates: list[Path] = []
    configured = os.getenv("PAPER_SEARCH_WEB_DIST")
    if configured:
        candidates.append(Path(configured).expanduser())
    if getattr(sys, "frozen", False):
        candidates.append(Path(getattr(sys, "_MEIPASS", ".")) / "web_dist")
    candidates.append(Path(__file__).resolve().parents[2] / "web" / "dist")
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            return candidate
    return None


class SPAStaticFiles(StaticFiles):
    """Static files that fall back to index.html so deep paths keep working.

    Unknown `/api/*` paths still return their original 404 so API clients get
    JSON errors instead of the SPA shell.
    """

    def __init__(self, directory: Path, **kwargs) -> None:
        super().__init__(directory=directory, **kwargs)
        self.index_path = directory / "index.html"

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as error:
            if (
                error.status_code == 404
                and not scope["path"].startswith("/api/")
                and self.index_path.is_file()
            ):
                return FileResponse(self.index_path)
            raise


def mount_web_app(app: FastAPI) -> bool:
    """Mount the built SPA at "/" when a build is available.

    Returns True when the WebUI is now served by the API process. Mounting is
    additive: existing API routes keep precedence over the static mount.
    """
    dist = locate_web_dist()
    if dist is None:
        logger.warning("WebUI dist not found; API-only mode (run `npm run build` in web/ to enable)")
        return False
    app.mount("/", SPAStaticFiles(directory=dist, html=True), name="web_app")
    return True
