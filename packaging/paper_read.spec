# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the 学术鸮 macOS app bundle."""

import os
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files

ROOT = Path(SPECPATH).resolve().parent
WEB_DIST = ROOT / "web" / "dist"
ICON = ROOT / "packaging" / "icon.icns"
APP_NAME = "学术鸮"

datas = collect_data_files("webview") + collect_data_files("paper_search", includes=["research/migrations/*.sql"])
binaries = []
if directory := os.environ.get("SCHOLAROWL_TECTONIC_DIR"):
    binaries.append((str(Path(directory) / "tectonic"), "tectonic"))
    datas.append((str(Path(directory) / "LICENSE"), "tectonic"))
if (WEB_DIST / "index.html").is_file():
    datas.append((str(WEB_DIST), "web_dist"))
else:
    raise SystemExit("web/dist 不存在：请先在 web 目录执行 npm run build。")

a = Analysis(
    [str(ROOT / "packaging" / "desktop_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.loops.asyncio",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.http.h11_impl",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "uvicorn.lifespan.off",
        "webview.platforms.cocoa",
    ],
    excludes=[
        "tkinter",
        "pytest",
        "playwright",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    console=False,
    icon=str(ICON) if ICON.is_file() and sys.platform == "darwin" else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

app = BUNDLE(
    coll,
    name=f"{APP_NAME}.app",
    icon=str(ICON) if ICON.is_file() else None,
    bundle_identifier="com.papersearch.desktop",
    info_plist={
        "CFBundleDisplayName": APP_NAME,
        "CFBundleName": APP_NAME,
        "NSHighResolutionCapable": True,
        "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        "LSApplicationCategoryType": "public.app-category.productivity",
    },
)
