# 智能论文搜索推荐系统：最终交接

更新日期：2026-08-13

## 当前结论

training-free 算法开发已经收口，正式运行时保持 P15R Flash Set-level Ranker 的检索与排序顺序；P23 展示边界固定为排序前 10 篇正式结果，其余候选为 `additional_items`。该变化不修改召回、P15R 排序或失败回退。当前没有开放的 P27 或其他算法调参合同。

唯一权威方案说明是：

- [training-free 最终方案与实验报告](docs/2026-08-10-training-free-final-architecture-and-results.md)
- [排版后的 Word 报告](docs/智能论文搜索系统-Training-Free最终方案与实验报告.docx)
- [文档索引](docs/README.md)
- [Frozen PaSa Test Runbook](docs/2026-08-05-frozen-pasa-test-runbook.md)

旧架构、F0–F14、P13–P26 规划和失败实验文件已从当前树删除，需要追溯时使用 Git 历史。

## 当前正式链路

`Query/Constraint parsing → bounded multi-source retrieval → one Evolver step → three-seed references-only citation expansion → stable-ID fusion → P15R Flash Top-20 → fixed formal Top-10 presentation`

- 模型：DeepSeek V4 Flash，`temperature=0`，thinking disabled；
- 正式输出：完成 Ranker 后取排序前 10 篇作为 `items`；
- 展示补充：第 11 至第 20 名放入 `additional_items`，不参与评分；
- 回退：Ranker 失败时确定性返回 E3-derived Top-5；
- 数据边界：元数据和摘要，不使用全文索引、PDF 库或微调模型。

## 最终证据

- Auto dev100：P/R/F1=`0.201031/0.182709/0.191432`，97/100 eligible；
- Auto test1000：P/R/F1=`0.169382/0.171591/0.170479`，927/1000 eligible，报告不完整；
- Real test50：P/R/F1=`0.356667/0.061736/0.105253`，50/50 complete，但历史暴露；
- P26 calibration24：最佳候选相对 P23 F1 仅 `+0.000860`，同时 Precision 和窄查询 F1 下降，因此拒绝。

完整口径与限制见最终报告。不得将上述结果表述为主办方隐藏集成绩。

## 本次收尾清理

- 删除 P14 Judge、P17–P22、P24–P26 已拒绝路线的一次性实现、runner、builder 与对应实验专用测试；
- 保留正式运行依赖的 P14 去重、P15R Ranker、P23 runtime output strategy；
- 只保留 P13、P15R、P23 和最终 dev100/Auto1000/Real50/T1F 高层结果日志；
- 失败路线的规划、报告、原始响应、缓存、ledger 和大体积逐 case 数据已从当前树删除；
- `docs/README.md` 只列最终交付文档，避免新窗口误执行历史路线。
- 发布源码包只收录清理后的运行代码、有效测试、冻结配置、最终报告与启动说明，不携带凭证、原始数据、缓存、SQLite 或历史响应。

## 产品与工程状态

- Web 提供“论文检索 / 知识库”、真实 search-job 阶段、Top-5 自动摘要、第 6–10 篇按需摘要、最近检索恢复和本地知识库 CRUD；
- 最近检索恢复只读取已保存结果和摘要缓存，不重新执行检索或模型调用；
- `data/searches.sqlite3` 保存 search jobs、摘要缓存、文件夹和论文元数据，不保存 PDF、全文或向量索引；
- `.github/workflows/ci.yml` 执行 pytest、Ruff、Vitest、TypeScript、Vite build 与 Playwright Chromium E2E；
- `compose.yaml` 提供 API、Nginx Web 和持久化命名卷，`.env.example` 只包含空凭证模板。

## 工作树规则

当前树已经完成最终交付清理。后续提交必须继续排除凭证、原始外部数据、运行缓存、SQLite 和模型响应。

继续工作前执行：

```bash
cd /path/to/intelligent-paper-search
git status --short
git diff --stat
git diff --check
```

提交前精确检查暂存清单和敏感信息扫描结果，不要把项目外凭证或忽略数据强制加入 Git。

## 下一步边界

安全的下一步只有交付整理、部署验收或主办方正式提交准备。若以后继续提高算法指标，应创建明确的新主要版本，使用新的独立 validation 数据，并先优化候选召回；不得继续根据已经查看的 Auto/Real test 反复调参。
