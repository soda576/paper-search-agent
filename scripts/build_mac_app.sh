#!/usr/bin/env bash
# Offline build; dependencies must already be available to PYINSTALLER_PYTHON.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BUILD_PYTHON="${PYINSTALLER_PYTHON:-$ROOT/.venv/bin/python}"
"$BUILD_PYTHON" -c 'import PyInstaller, webview, Cocoa, WebKit, Quartz, Security, UniformTypeIdentifiers' || {
  echo "缺少本机桌面构建依赖；请提供已有离线环境 PYINSTALLER_PYTHON/PYTHONPATH。不会联网安装。" >&2
  exit 1
}
if [ "${PAPER_SEARCH_SKIP_WEB_BUILD:-0}" != "1" ]; then
  test -d web/node_modules || { echo "缺少 web/node_modules；不会联网安装。" >&2; exit 1; }
  (cd web && npm run build)
fi
test -f web/dist/index.html
if [ -d "dist/学术鸮.app" ]; then
  test -n "${PAPER_SEARCH_PREVIOUS_BUNDLE_DIR:-}" || {
    echo "请设置 PAPER_SEARCH_PREVIOUS_BUNDLE_DIR 保存旧 bundle 后再构建。" >&2
    exit 1
  }
  mkdir -p "$PAPER_SEARCH_PREVIOUS_BUNDLE_DIR"
  test ! -e "$PAPER_SEARCH_PREVIOUS_BUNDLE_DIR/学术鸮.app"
  mv "dist/学术鸮.app" "$PAPER_SEARCH_PREVIOUS_BUNDLE_DIR/学术鸮.app"
fi
"$BUILD_PYTHON" -m PyInstaller --noconfirm --clean packaging/paper_read.spec
codesign --force --deep --sign - "dist/学术鸮.app"
echo "构建完成：$ROOT/dist/学术鸮.app"
echo "隔离验证：open dist/学术鸮.app --args --data-root /绝对路径/isolated-root"
