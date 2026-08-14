# Frozen PaSa Test Harness Runbook

> T0 historical readiness document；T1F 为当前唯一执行合同。

状态：**T0 complete；T1 not authorized**

本 Runbook 只定义下一阶段的受控命令，不在 T0 执行。T0 没有下载、读取或运行
AutoScholarQuery test / RealScholarQuery test，也没有调用真实 API、模型、论文 Provider、
Serper 或 benchmark。

## T0 冻结身份

- runtime：P15R Flash Ranker + P23 `largest_gap_g10`；每条 case 使用
  `competition_mode=true`、`top_k=20`、`published_before=query_date`；正式评分只使用
  `SearchResults.items`。
- Auto 本地角色：`frozen_public_test`；当前 `available=false`、`sha256=null`。
- Real 本地角色：`historically_exposed_test`；只记录已知 SHA，不在 T0 读取内容。
- `test_guided=false`；T1 的 Auto 结果不得反馈当前版本。
- 冻结清单：`evaluation/configs/pasa-p23-frozen-test-v1.json`。

## T1 授权后的唯一顺序

用户单独授权后，先只下载 pinned revision 的 Auto 文件，不下载 train、paper database、
模型、PDF 或全文：

```bash
hf download CarlanLark/pasa-dataset AutoScholarQuery/test.jsonl \
  --repo-type dataset \
  --revision 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --local-dir data/evaluation-external/pasa
```

下载后在同一冻结窗口中记录 SHA、行数、qid 唯一性和 adapter issue；以下命令只在 T1 执行：

```bash
AUTO_PATH=data/evaluation-external/pasa/AutoScholarQuery/test.jsonl
AUTO_SHA="$(shasum -a 256 "$AUTO_PATH" | awk '{print $1}')"
.venv/bin/python - "$AUTO_PATH" "$AUTO_SHA" <<'PY'
import sys
from pathlib import Path
from paper_search.evaluation.adapters.pasa import load_pasa_auto_scholar_query_test

path = Path(sys.argv[1])
expected_sha = sys.argv[2]
import hashlib
actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
assert actual_sha == expected_sha
adapted = load_pasa_auto_scholar_query_test(path, upstream_version="232428b0c867268c3b8ded90db4d98c1b30501d6")
assert len({case.case_id for case in adapted.cases}) == len(adapted.cases)
print({"sha256": actual_sha, "rows": len(path.read_text().splitlines()), "cases": len(adapted.cases), "issues": len(adapted.issues)})
PY
```

冻结最终代码 SHA 必须由实际当前 HEAD 取得并写入 manifest；不能留下手填的 SHA：

```bash
T1_SYSTEM_SHA="$(git rev-parse HEAD)"
.venv/bin/python - "$T1_SYSTEM_SHA" "$AUTO_SHA" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

manifest_path = Path("evaluation/configs/pasa-p23-frozen-test-v1.json")
payload = json.loads(manifest_path.read_text())
payload["frozen_system_sha"] = sys.argv[1]
payload["auto"]["available"] = True
payload["auto"]["sha256"] = sys.argv[2]
temporary = manifest_path.with_suffix(".json.tmp")
temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
temporary.replace(manifest_path)
print({"frozen_system_sha": payload["frozen_system_sha"], "auto_sha256": payload["auto"]["sha256"]})
PY
```

更新后运行一次不触发 benchmark 的本地验证，再进入 Auto-first：

```bash
T1_SYSTEM_SHA="$(git rev-parse HEAD)"
.venv/bin/python -m paper_search.evaluation.frozen_pasa_test_runner \
  --dataset pasa-auto-test \
  --cases data/evaluation-external/pasa/AutoScholarQuery/test.jsonl \
  --output-dir evaluation/reports/pasa-frozen-test/auto-v1 \
  --upstream-version 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --system-version "$T1_SYSTEM_SHA" \
  --freeze-manifest evaluation/configs/pasa-p23-frozen-test-v1.json \
  --live --confirm-frozen-test
```

Auto 完成并冻结其报告后，不改代码、Prompt、Schema、来源、预算或 manifest，再以完全相同
的 `T1_SYSTEM_SHA` 运行 Real。Real 的已知 SHA 必须先通过 manifest 校验，不能称为盲测：

```bash
.venv/bin/python -m paper_search.evaluation.frozen_pasa_test_runner \
  --dataset pasa-real-test \
  --cases data/evaluation-external/pasa/RealScholarQuery/test.jsonl \
  --output-dir evaluation/reports/pasa-frozen-test/real-v1 \
  --upstream-version 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --system-version "$T1_SYSTEM_SHA" \
  --freeze-manifest evaluation/configs/pasa-p23-frozen-test-v1.json \
  --live --confirm-frozen-test
```

## 恢复与停止

只允许同一 fingerprint 的显式中断恢复一次；继续使用原输出目录和同一 manifest：

```bash
.venv/bin/python -m paper_search.evaluation.frozen_pasa_test_runner \
  --dataset pasa-auto-test \
  --cases data/evaluation-external/pasa/AutoScholarQuery/test.jsonl \
  --output-dir evaluation/reports/pasa-frozen-test/auto-v1 \
  --upstream-version 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --system-version "$T1_SYSTEM_SHA" \
  --freeze-manifest evaluation/configs/pasa-p23-frozen-test-v1.json \
  --recover-interrupted --live --confirm-frozen-test
```

Schema、ID-set、manifest、数据 SHA 或 runner 错误应落盘并停止对应 case；基础设施失败不伪装
成 Recall=0。T1 输出目录包含 `attempts.jsonl`、`records/`、`summary.json` 和
`final-report.md`；不得用 test 结果调参或启动新算法阶段。

## 保守成本外推（非承诺）

基于 P23 dev100 的历史遥测，仅作 T1 预算与墙钟规划：Auto1000 约 8,460 Provider attempts、
3,500 Flash attempts、19.64M Flash tokens；Real50 约 423 Provider attempts、175 Flash
attempts、0.98M Flash tokens。串行总时长约 20–35 小时，受 Provider/Flash 延迟和失败恢复
影响；本报告不作价格承诺。

T0 完成后，唯一下一步是用户单独授权上述 T1 下载和 Auto-first / Real-second 执行。
