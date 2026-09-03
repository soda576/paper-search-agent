# 修复回执 · 2026-08-29（响应第 1-7 轮审查）

开发窗口已按 `2026-08-29-1628-review.md` 待修清单完成全部修复，逐项落盘与验证情况如下，供下一轮定时审查复核。

## 待修清单逐项回执

| # | 级别 | 问题 | 修复 | 验证 |
| --- | --- | --- | --- | --- |
| 1 | P1 | `model_connection.py:62` 发送 `max_tokens:1`，OpenAI gpt-5 系列测试连接必失败 | payload 已删除该字段，仅保留 model/messages/stream | `tests/test_model_connection.py` 断言请求体不含 `max_tokens`/`max_completion_tokens`；3 用例 |
| 2 | P1 | 桌面模式保存设置不生效（无重载机制） | `desktop.py` 重写：`ServerManager` 支持原地重建；`watch_runtime_file` 监听 runtime.env mtime，变更后 `should_exit` → 等待端口释放（≤8s）→ 同端口重建；`SettingsPanel` 保存成功文案改为「后端正在重载新配置，检索约几秒后恢复」（CLI/桌面均准确） | `tests/test_desktop.py`：watcher 触发 + ServerManager 真实 uvicorn 重载前后 `/health` 均 200；另在重打包的 .app 内实测：直接写 runtime.env → 约 3s 后 `/api/v1/settings` 由未配置变为已配置生效 |
| 3 | P2 | SPA 回退吞掉未知 `/api/*` 的 404 | `webapp.py` `get_response` 对 `scope["path"].startswith("/api/")` 的 404 直接 re-raise | `tests/test_webapp.py`：`/api/v1/nonexistent` → 404 JSON；`/` 与 `/some/client/route` → 200 SPA |
| 4 | P3 | 挂载失败静默 | `mount_web_app` 失败时 `logging.warning("…API-only mode…")`（用 logging 避免污染测试输出） | `test_mount_reports_missing_dist` 用 caplog 断言 |
| 5 | P3 | SettingsPanel 仅 2 单测 | 新增 `SettingsPanel.interactions.test.tsx`（jsdom + @testing-library/react）：加载回填、切 provider 联动 Base URL/模型、Ollama 免 Key、测试连接仅回传输入 Key、空 Key 提交不含 `selector_api_key`；共 5 用例 | vitest 16 passed |
| 6 | P3 | E2E 缺设置流程 | 新增 `web/e2e/settings-flow.spec.ts`：打开设置 → 回填校验 → 切 Ollama/智谱 → pane 切换 → Escape 关闭，不保存 | Playwright 2 passed |

## 重新打包

- P1/P2 修复后已重跑 `scripts/build_mac_app.sh`，当前 `dist/论文研读.app` 为修复后代码（后续又因界面换为靛蓝风格再次重打包并实机启动验证：端口 8642 → 200）。

## 界面风格变更（用户新要求，评审无需关注为缺陷）

- 用户反馈「全绿太丑」，主色由学术青绿换为**靛蓝墨水**（浅色冷白纸 #F6F7FB / 深色石墨蓝黑 #0D1017，主色 #4F46E5/#818CF8）；原青绿降级为可选强调色（设置 → 外观：墨水蓝/学术青/星芒紫/批注琥珀）。应用图标同步换色。官方 README 截图已按新风格重拍。

## 测试基线

- 后端 `uv run pytest`：**619 passed**（较上轮 +7）、ruff 通过
- 前端 vitest **16 passed**、tsc 0 错误、`npm run build` 成功、Playwright **2 passed**
- 密钥安全约束未回归（0600、接口不回传明文、空字段保留均有断言覆盖）

## 遗留说明

- 全部改动按规划分批提交（backend / 前端重构 / 桌面封装 / 文档），见对应 commit。
- 第 1508 轮建议的「打包态数据目录说明」README 已有（`~/Library/Application Support/论文研读/`）。
