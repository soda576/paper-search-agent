# T1F PaSa Final Frozen Evaluation Report

Status: complete. The frozen P23 `largest_gap_g10` runtime was executed once on the pinned Auto test1000 and the independent Real test50. No P14–P25 algorithm route, prompt tuning, Top-K search, Asta benchmark, remote Git operation, or host submission was run.

## Frozen identity and scope

| Field | Value |
|---|---|
| Frozen strategy | `largest_gap_g10`, `competition_mode=true` |
| Frozen runtime code / execution SHA | `f87afef34a3e9959b5fadd3c22902a034fb3bb9f` |
| Manifest freeze commit | `3e8be385b8ee4ff927f6db5a14507fb11edf9bce` |
| Manifest canonical SHA | `d83053904fd30326a54cfd23ad02e9e2cf04e99afa563893fc457688416e3b00` |
| Manifest file SHA-256 | `54a67270686281d26266279004e48f356173d44866f2c4afaf69d63310b70a42` |
| Planning SHA | `1cbe838884c7c1390c9d484818d92539aab9d6c2` |
| Python / dependency lock | `3.12.13`; pyproject `2dece0cdcb3a441ac0d0e4fc1ff30f7f161c216a256921ba6ca75858ee64966a`; uv.lock `c15ccad080e9e94f25792950a3193beb7d68972edaf5094cdcd976b7ede64aa2` |
| Scorer | `pasa-title-letters-v1`; SHA `af56b1d88fb0c8ffceec2c3269ef97652380c78b1fe7943c40cc8dbc0fa87902` |
| Runtime fingerprint | `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13` |
| P15R configuration fingerprint | `62461b4679392c404c19175c8d25253cdea50e6548fca076b1cc0f2aaa09c7dd` |

The runtime used DeepSeek V4 Flash with thinking disabled, serial provider fan-out, `case_concurrency=1`, metadata-only retrieval, no local BM25, no full-text index, and no local paper database. Auto data SHA is `7d8c7f59b289a54912c38cf204d16dbfec14ca35de850b9978b4051ad43a8b36`; Real data SHA is `b3b570411ce2399ce4ea145ba9b2d3d0048b248030edeeb44ba95a7e9dc575c2`. Both datasets use upstream revision `232428b0c867268c3b8ded90db4d98c1b30501d6`.

## Official metrics

Scores use formal `items` only; `additional_items` never enter scoring. Macro Precision and Recall are the official PaSa aggregates. Comparable macro F1 is the harmonic mean of those two aggregates. Mean per-case F1 and micro P/R/F1 are supplementary.

| Dataset | Terminal / expected | Quality eligible | Infra failures | Non-infra failures | Report status | Macro P | Macro R | Comparable macro F1 | Mean case F1 | Micro P / R / F1 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| AutoScholarQuery test1000 | 1000 / 1000 | 927 | 30 | 43 | `incomplete` (classified failures; no official score) | 0.169382 | 0.171591 | 0.170479 | 0.157124 | 0.143328 / 0.118314 / 0.129625 |
| RealScholarQuery test50 | 50 / 50 | 50 | 0 | 0 | `complete` | 0.356667 | 0.061736 | 0.105253 | 0.098386 | 0.333333 / 0.043038 / 0.076233 |

The Auto report is explicitly incomplete because 73 cases have classified failures; its metrics are diagnostic aggregates over 927 eligible cases, not a formal complete test score. Real is a complete, historically exposed test, not a blind holdout.

## Retrieval and output diagnostics

| Dataset | Raw/Crawler Recall | Raw/Crawler R@20 | Raw/Crawler R@50 | Raw/Crawler R@100 | Formal K distribution | Ranker success / no-ranker fallback |
|---|---:|---:|---:|---|---|---:|
| Auto1000 | 0.584738 / 0.584738 | 0.227997 / 0.227997 | 0.314941 / 0.314941 | 0.409363 / 0.409363 | K=0:74, K=1:174, K=2:675, K=3:23, K=4:21, K=5:33 | 924 / 76 |
| Real50 | 0.411311 / 0.411311 | 0.123642 / 0.123642 | 0.196281 / 0.196281 | 0.247946 / 0.247946 | K=1:5, K=2:40, K=3:3, K=4:2 | 50 / 0 |

The manifest marks the raw/crawler comparison as not protocol-comparable (`raw_crawler_protocol_comparable=false`); equal values are reported for audit, not as evidence of equivalence.

## Failure and recovery semantics

Auto failures were fully classified: 43 `VALIDATIONERROR` (deterministic non-infrastructure validation failures) and 30 `ALL_SOURCES_FAILED` (infrastructure/search availability failures). Neither class was used to inflate quality by silently changing the denominator, and no failed fingerprint was re-called unless the frozen transient-recovery rule allowed it. Four interrupted claims were recovered exactly once: `AutoScholarQuery_test_30`, `_290`, `_367`, and `_679`. Real had 50 completed cases, no failures, and no recovery. Unknown usage was 0 in both datasets.

The final aggregate Auto and Real results are retained in this report and in the
dataset-specific `final-report.md` files. Per-case responses, attempt ledgers,
record indexes, locks, and recovery databases were removed from the final source
tree after the frozen results were consolidated; their historical versions remain
available through Git history.

## Usage, latency, and cache accounting

| Dataset | Provider / HTTP / API attempts | Flash attempts | Model tokens | Stage attempts (augmenter / evolver / ranker) | Unknown usage | p50 / p95 ms | Cache reuse | Recovered claims |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Auto1000 | 10,107 / 10,019 / 20,467 | 924 | 10,157,290 | 922 / 927 / 924 | 0 | 49,528 / 88,817 | 619 | 4 |
| Real50 | 542 / 542 / 1,210 | 50 | 582,118 | 50 / 50 / 50 | 0 | 51,863 / 72,926 | 0 | 0 |
| Total | 10,649 / 10,561 / 21,677 | 974 | 10,739,408 | — | 0 | dataset-specific above | 619 | 4 |

The recorded stage-token fields are augmenter/evolver/ranker `521,978 / 4,462,819 / 0` for Auto and `28,756 / 252,970 / 0` for Real; total model tokens remain the authoritative charged total and no usage was treated as zero when unknown. Auto evidence occupies about 202 MB and Real evidence about 9.4 MB.

## Constraints and non-goals honored

- No test labels, gold data, or evaluation results entered model prompts or recovery decisions.
- No full-text index or local paper database was used; retrieval was online metadata/API only, so online API drift remains a limitation.
- RealScholarQuery is historically exposed and is reported with that role.
- No AutoScholarQuery dev1,000, Auto/Real/Asta benchmark test outside this frozen contract, or remote operation was run.
- The pre-existing dirty worktree and historical/contaminated evidence were preserved; only this final report is intended for the final evidence commit.

## Verification and local commit

- Full non-benchmark pytest: `748 passed in 6.59s`.
- Full Ruff: `.venv/bin/ruff check src tests` — all checks passed.
- `git diff --check` — passed.
- Sensitive-information scan — passed; only configuration names and test placeholder secrets were found, with no credential material in the final report or frozen evidence.
- No frozen-test process or output lock remained active at verification.

The local evidence commit is intentionally separate from the frozen runtime/manifest commit above; no push, merge, PR, or remote Git operation is performed. The final handoff records the resulting commit SHA and exact staged paths.
