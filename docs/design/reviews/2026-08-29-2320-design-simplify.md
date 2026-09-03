# 设计修订指令 · 界面简洁化 · 2026-08-29 23:20

## 用户反馈（原话）

「前端界面不要太绿了 / 想要简洁一点的，不要有很多解释性的文字 / 想要封装成本地的 mac 软件形式」。

- 去绿：✅ 已由 indigo 墨蓝主题解决（commit 8a6faa2），保持即可，后续勿再回退到 teal。
- Mac 封装：✅ 已完成（commit bd31ac8，dist/论文研读.app 实机验证通过），无需再动。
- **简洁化：待实施，即本清单。**

## 修改清单（全部为删减/精简，不改任何功能逻辑）

### 1. 首页 `web/src/SearchPage.tsx`
- `:72` 删除 `hero-badge`（TRAINING-FREE · MULTI-AGENT RETRIEVAL 徽章）。
- `:78-81` 删除 `hero-sub` 整段流程说明。
- `:93-100` 删除 `source-pills`（OpenAlex/Semantic Scholar/arXiv/Crossref/PubMed 胶囊条）。
- `:109-117` 示例问句区：删除「试试这样问：」hint 文本，仅保留 3 个可点击 chips。
- `:119-160` 删除整个 `feature-strip`（可解释的重排 / 一跳引用扩展 / 本地知识库 三张特性卡）。
- 「最近检索」保留标题，删除其下 small 说明「保存在本机，可恢复结果」。

### 2. 顶栏 `web/src/App.tsx`
- `:379` 删除品牌副标题「本地版 · TRAINING-FREE」，只留「论文研读」。

### 3. 设置面板 `web/src/SettingsPanel.tsx`
- `:227-230` 删除侧栏标题下小字「所有配置仅保存在这台电脑」。
- 删除四处 `pane-desc` 段落：`:254-257`（模型服务）、`:381`（学术数据源）、`:483`（外观）、`:547`（数据与关于）。
- 删除 `field-hint`：`:284`（仅保存在本机…）、`:307`（切换服务商时自动填充…）、`:321`（预设 N 个…整段）。
- `:368` 保存反馈精简为「已保存。」；重载期间的提示保留一行短版（「后端重载中…」）。
- `:373` 删除底部长说明（空白 Key 会保留…0600 权限…）。
- 「测试连接」旁的常态提示「保存前先验证 Key 与模型是否可用」删除（只在测试完成后显示结果状态）。
- 数据与关于页 `data-row` 的说明各精简为单行路径/版本号。

### 4. 论文卡 `web/src/PaperCard.tsx`
- 摘要框保留「AI 摘要」徽章，删除「基于论文摘要」small（约 `:76` 区域 summary-head 内）。

### 5. 视觉密度 `web/src/app.css`
- `search-hero` 区上下留白缩减约 30%，主标题字号略降一档，使搜索框进入首屏更靠上位置。
- 被删元素对应的 CSS 规则（hero-badge/hero-sub/source-pills/feature-strip/feature-card 等）一并清理。

## 不变项

indigo 强调色、宋体 serif 标题、深浅双主题、全部功能行为、「开始检索」等 E2E 断言文案（若删除影响断言需同步 spec）。

## 验收标准

1. 首屏一屏内可见搜索框；四个主界面无成段解释文字（短标签/占位符除外）。
2. `uv run pytest`、`npx tsc -b`、`npx vitest run`、`npx playwright test` 全绿。
3. `scripts/build_mac_app.sh` 重打包，实机双击验证。
4. 全部改动提交；顺带清理根目录遗留的 3 张旧截图（screenshot-home.png / screenshot-library.png / screenshot-search-results.png，删除或入 .gitignore）。
