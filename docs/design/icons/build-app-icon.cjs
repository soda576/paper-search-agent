/* 从 icons.js 生成应用图标母版 HTML。
   用法: node docs/design/icons/build-app-icon.cjs [slug]        -> packaging/icon.html
         node docs/design/icons/build-app-icon.cjs --micro       -> packaging/icon_micro.html（16/32 档）*/
const fs = require('fs');
const path = require('path');

const args = process.argv.slice(2);
const micro = args.includes('--micro');
const slug = args.find((a) => !a.startsWith('--')) || 'owl';

const fakeWindow = {};
new Function('window', fs.readFileSync(path.join(__dirname, 'icons.js'), 'utf8'))(fakeWindow);

let set = fakeWindow.ICON_MICRO;
let out = path.join(__dirname, '..', '..', '..', 'packaging', 'icon_micro.html');
if (!micro) {
  set = fakeWindow.ICON_SETS.find((d) => d.slug === slug);
  if (!set) {
    throw new Error(`未找到方案 "${slug}"，可选: ${fakeWindow.ICON_SETS.map((d) => d.slug).join(', ')}`);
  }
  out = path.join(__dirname, '..', '..', '..', 'packaging', 'icon.html');
}

fs.writeFileSync(
  out,
  `<!doctype html>
<!-- 由 docs/design/icons/build-app-icon.cjs 从 docs/design/icons/icons.js 生成，请勿手改。 -->
<!-- 应用图标：${set.name}（${set.en}）· 铅绘学术 · 1024 母版 -->
<html>
<head>
<meta charset="utf-8">
<style>
  html, body { margin: 0; padding: 0; width: 1024px; height: 1024px; overflow: hidden; background: transparent; }
  svg { display: block; }
</style>
</head>
<body>
${fakeWindow.renderTile(set, 1024)}
</body>
</html>
`
);
console.log(`已生成 ${out}（${set.name} / ${set.slug}）`);
