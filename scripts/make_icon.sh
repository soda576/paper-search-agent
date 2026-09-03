#!/usr/bin/env bash
# 从 packaging/icon.html 渲染 macOS 应用图标并生成 icon.icns。
# 若存在 packaging/icon_micro.html，16/32 三档改用该简化母版，避免细线糊掉。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PACK="$ROOT/packaging"

cd "$ROOT/docs/design"
node capture-icon.cjs

ICONSET="$PACK/icon.iconset"
rm -rf "$ICONSET"
mkdir -p "$ICONSET"
for spec in "16 icon_16x16.png" "32 icon_16x16@2x.png" "32 icon_32x32.png" "64 icon_32x32@2x.png" "128 icon_128x128.png" "256 icon_128x128@2x.png" "256 icon_256x256.png" "512 icon_256x256@2x.png" "512 icon_512x512.png" "1024 icon_512x512@2x.png"; do
  size="${spec%% *}"
  name="${spec#* }"
  sips -z "$size" "$size" "$PACK/icon_1024.png" --out "$ICONSET/$name" >/dev/null
done

if [ -f "$PACK/icon_micro.html" ]; then
  echo "==> 16/32 档使用小尺寸简化母版"
  node capture-icon.cjs icon_micro.html icon_micro_1024.png
  for spec in "16 icon_16x16.png" "32 icon_16x16@2x.png" "32 icon_32x32.png"; do
    size="${spec%% *}"
    name="${spec#* }"
    sips -z "$size" "$size" "$PACK/icon_micro_1024.png" --out "$ICONSET/$name" >/dev/null
  done
fi

iconutil -c icns "$ICONSET" -o "$PACK/icon.icns"
echo "已生成 $PACK/icon.icns"
