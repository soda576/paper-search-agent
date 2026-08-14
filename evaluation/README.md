# Evaluation boundary

本目录只保留最终 Training-Free 方案仍需要的评测入口、冻结配置和小型
元数据。原始外部数据位于 Git 忽略的 `data/evaluation-external/`，不得随
源码包或公开仓库分发。

## 当前正式方案

正式链路固定为：Query Router → 一次 Query Evolver → references-only
一跳 Citation → 稳定 ID 融合 → P15R Flash Set-level Ranker → 固定 Top-10
展示边界。竞赛模式只对 `items` 计分，
`additional_items` 仅用于界面补充展示。

最终算法、数据边界、指标和运行方式统一记录在：

- `docs/2026-08-10-training-free-final-architecture-and-results.md`
- `docs/智能论文搜索系统-Training-Free最终方案与实验报告.docx`

## 数据集角色

| 数据 | 用途 | 当前口径 |
| --- | --- | --- |
| `sample_cases.jsonl` | 离线管线冒烟 | 不是正式指标 |
| `benchmark_cases.jsonl` | 本地工程回归 | 不是官方/公开测试成绩 |
| AutoScholarQuery dev | 开发与方案选择 | development only |
| AutoScholarQuery test | 冻结后的公开测试 | `frozen_public_test` |
| RealScholarQuery test | 泛化诊断 | `historically_exposed_test` |
| AstaBench | 辅助外部评测 | 不替代 PaSa 口径 |

Auto/Real 的上游 split 保持为 `EXTERNAL_TEST`。Gold ID、答案标题和 scorer
输出只能出现在离线评分层，不能进入运行时状态、Prompt、动作选择或停止条件。

## 指标说明

Precision 和 Recall 按每条 query 的预测集合与 gold 集合计算后做 macro
平均；报告中的 macro F1 是由每条 query 的 Precision/Recall 计算 F1 后再做
macro 平均。PaSa 原始公开输出若未直接给出 F1，应明确称为本项目按相同预测/
gold 集合派生的 F1，不能冒充主办方隐藏榜成绩。

基础设施失败必须单独记录并从质量分母排除，不能静默计为 Recall=0；不可观测
字段保留为 `null`，不能填 0。

## 可执行入口

- `paper_search.evaluation.runner`：确定性离线冒烟。
- `paper_search.evaluation.frozen_pasa_test_runner`：冻结的 Auto/Real 测试入口。
- `evaluation/configs/pasa-p23-frozen-test-v1.json`：最终冻结配置。

失败或无明确收益的实验路线及其原始模型响应、缓存、ledger、大型逐 case JSON、
专用执行器和测试已经从最终工作树移除。当前只保留 P13、P15R、P23 与最终
PaSa 冻结评测的高层结果日志；需要追溯其他实验时使用 Git 历史。

## 验证

```bash
.venv/bin/pytest -q
.venv/bin/ruff check src tests
git diff --check
```
