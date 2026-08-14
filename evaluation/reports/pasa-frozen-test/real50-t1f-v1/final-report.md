# Frozen PaSa Test Harness Report

- dataset: `pasa-real-scholar-query-test`
- role: `historically_exposed_test`
- upstream_version: `232428b0c867268c3b8ded90db4d98c1b30501d6`
- attempted cases: 50
- expected cases: 50
- report status: `complete`
- official score available: `true`
- quality-eligible: 50
- infrastructure failures: 0
- non-infrastructure failures: 0
- test_guided=false
- additional_items_scored=false

## Metrics

| set | Precision | Recall | F1 |
|---|---:|---:|---:|
| macro | 0.356667 | 0.061736 | 0.105253 |
| micro | 0.333333 | 0.043038 | 0.076233 |

## Usage and identity

- formal output average: 2.040
- provider/API attempts: 542/1210
- provider HTTP attempts: 542
- Flash attempts: 50
- model tokens: 582118
- stage attempts (augmenter/evolver/ranker): 50/50/50
- stage tokens (augmenter/evolver/ranker): 28756/252970/0
- unknown usage attempts: 0
- latency p50/p95 (ms): 51863/72926
- cache reuse: 0
- system SHA-256: `77286935cbd799b50c2922f4e7fc376310f3b84d9f978a50b4b8a82bd37305f2`
- config SHA-256: `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13`
- data SHA-256: `b3b570411ce2399ce4ea145ba9b2d3d0048b248030edeeb44ba95a7e9dc575c2`
- scorer SHA-256: `af56b1d88fb0c8ffceec2c3269ef97652380c78b1fe7943c40cc8dbc0fa87902`
- runtime fingerprint: `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13`
- raw/crawler Recall: 0.4113112085049258/0.4113112085049258
- raw R@20/50/100: 0.12364221986290419/0.19628069907436835/0.24794596819123882
- crawler R@20/50/100: 0.12364221986290419/0.19628069907436835/0.24794596819123882

## Failure semantics

Infrastructure failures are excluded from the quality denominator and retain null metrics.
