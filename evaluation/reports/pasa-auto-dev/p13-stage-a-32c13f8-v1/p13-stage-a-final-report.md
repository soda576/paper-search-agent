# P13 Stage A — AutoScholarQuery dev100 final audit

Status: complete; paused before E4/Judge.

## Identities and scope

- Algorithm system version: `32c13f89a825a03cb6638e09b688fedb0f7056bb`.
- Evaluation harness version: `6a5708a26a225fdfeec717ddc2d7760a773f12ac`.
- Dataset: fixed-revision AutoScholarQuery `dev.jsonl` (`232428b0c867268c3b8ded90db4d98c1b30501d6`), deterministic dev100 only.
- No E4/Judge, dev1,000, Auto test, Real test, or Asta evaluation was run.
- Current Git HEAD: `6a5708a26a225fdfeec717ddc2d7760a773f12ac`; unrelated pre-existing documentation, Asta, and historical-report changes remain unstaged and were not altered.

## Stage aggregates

| stage | Raw/Crawler R | R@20 | R@50 | R@100 | macro P | macro R | macro F1 | API | model Token | p50/p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 | 0.5058 | 0.2492 | 0.3027 | 0.3400 | 0.0083 | 0.3400 | 0.0160 | 1625 | 208124 | 36242/68304 |
| E2 | 0.5508 | 0.2675 | 0.3427 | 0.3750 | 0.0087 | 0.3750 | 0.0168 | 1693 | 780837 | 42921/76764 |
| E3 | 0.6457 | 0.3023 | 0.3688 | 0.4068 | 0.0103 | 0.4068 | 0.0198 | 2250 | 780837 | 62840/102088 |

All three stages have 100/100 quality-eligible cases and zero infrastructure-failed cases.

Actual wall time was E1 `1,051.51s`, E2 `1,084.03s`, and E3 `4,414.93s`.

## Net changes

- E2 − E1: Raw/Crawler Recall `+0.0450`; R@100 `+0.0350`; macro F1 `+0.0008`; API `+68`; model Token `+572713`.
- E3 − E2: Raw/Crawler Recall `+0.0949`; R@100 `+0.0318`; macro F1 `+0.0030`; API `+557`; incremental model Token `0` (E3 exactly reuses E2 model traces).

## Hard-gate audit

- E1: 100 canonical Router snapshots, all non-empty `deepseek-v4-pro` traces with Token > 0 and no unresolved `QUERY_AUGMENTATION_FAILED`.
- E2: 100 snapshots, exactly one `deepseek-v4-flash` Evolver trace per case, each with Token > 0.
- E3: 100 snapshots, exactly one citation expansion stat per case, `seed_count=3`, relation type `REFERENCES` only; no E3 model invocation.
- Router recovery: 79 original valid E1 snapshots were reused without model/paper API calls. `AutoScholarQuery_dev_997` attempt 1 remains archived with SHA-256 `f0c4535a3871f027439919256f6fa3d4ae8576e59a761383c285729f650a03cd`; attempt 2 succeeded as the canonical Pro snapshot.

## Failure semantics and audit data

- E2/E3 retain model fallback reasons: CRAWLER_OUTPUT_TRUNCATED, CRAWLER_OUTPUT_JSON_INVALID; they are not counted as infrastructure failures.
- E3 citation failure entries: 99 across 65 cases. Provider/Agent status counts, every per-case gold gain/loss, and citation failure strings are in `p13-stage-a-case-gold-deltas.json`.
- The JSON audit includes raw-pool and top100 deltas for every case; it is computed offline after evaluation only and is not part of runtime state or action selection.

## Stage B decision

E3 has reproducible positive Raw/Crawler Recall, R@100, and macro-F1 deltas versus E2. This satisfies the evidence condition to consider an E4/Judge evaluation, but Stage B is intentionally not started pending user authorization.
