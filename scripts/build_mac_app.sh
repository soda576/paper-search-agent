#!/usr/bin/env bash
# 构建学术鸮 macOS 桌面应用（dist/学术鸮.app）。
# 用法: scripts/build_mac_app.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_NAME="学术鸮"  # 与 packaging/paper_read.spec 的 APP_NAME 保持一致
cd "$ROOT"

echo "==> 1/4 构建 WebUI 产物"
cd web
if [ ! -d node_modules ]; then
  npm ci
fi
npm run build
cd "$ROOT"

echo "==> 2/4 同步 Python 依赖（含桌面 extra）"
uv sync --extra desktop

if [ ! -f packaging/icon.icns ]; then
  echo "==> 2.5 生成应用图标"
  scripts/make_icon.sh
fi

echo "==> 3/4 PyInstaller 打包"
uv run --with "pyinstaller>=6.14" pyinstaller --noconfirm --clean packaging/paper_read.spec

echo "==> 4/4 Ad-hoc 签名（本机运行无需开发者证书）"
codesign --force --deep --sign - "dist/${APP_NAME}.app"

echo
echo "构建完成：$ROOT/dist/${APP_NAME}.app"
echo "双击打开，或执行: open dist/${APP_NAME}.app"
