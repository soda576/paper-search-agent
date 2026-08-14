# Frozen PaSa Test Harness Report

- dataset: `pasa-auto-scholar-query-dev100-t1f`
- role: `frozen_public_test`
- upstream_version: `232428b0c867268c3b8ded90db4d98c1b30501d6`
- attempted cases: 100
- expected cases: 100
- report status: `incomplete`
- official score available: `false`
- quality-eligible: 97
- infrastructure failures: 0
- non-infrastructure failures: 3
- test_guided=false
- additional_items_scored=false

## Metrics

| set | Precision | Recall | F1 |
|---|---:|---:|---:|
| macro | 0.201031 | 0.182709 | 0.191432 |
| micro | 0.162651 | 0.099265 | 0.123288 |

## Usage and identity

- formal output average: 1.773
- provider/API attempts: 1026/1972
- provider HTTP attempts: 1026
- Flash attempts: 97
- model tokens: 1076193
- stage attempts (augmenter/evolver/ranker): 97/97/97
- stage tokens (augmenter/evolver/ranker): 54779/470065/0
- unknown usage attempts: 0
- latency p50/p95 (ms): 62296/94100
- cache reuse: 0
- system SHA-256: `f9944d28e411baa1192d0792f171bbea511e8a732d9fe5f61b92d48fe19347b8`
- config SHA-256: `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13`
- data SHA-256: `e79062f4399b098f8dbbe41fdcc346caf2f1391a8fa439f902e9f823cb766751`
- scorer SHA-256: `af56b1d88fb0c8ffceec2c3269ef97652380c78b1fe7943c40cc8dbc0fa87902`
- runtime fingerprint: `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13`
- raw/crawler Recall: 0.5302847639187845/0.5302847639187845
- raw R@20/50/100: 0.2431756101859195/0.29690941933209974/0.3602619173495462
- crawler R@20/50/100: 0.2431756101859195/0.29690941933209974/0.3602619173495462

## Failure semantics

Infrastructure failures are excluded from the quality denominator and retain null metrics.
