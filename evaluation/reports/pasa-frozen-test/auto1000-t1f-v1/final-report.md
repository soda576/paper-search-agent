# Frozen PaSa Test Harness Report

- dataset: `pasa-auto-scholar-query-test`
- role: `frozen_public_test`
- upstream_version: `232428b0c867268c3b8ded90db4d98c1b30501d6`
- attempted cases: 1000
- expected cases: 1000
- report status: `incomplete`
- official score available: `false`
- quality-eligible: 927
- infrastructure failures: 30
- non-infrastructure failures: 43
- test_guided=false
- additional_items_scored=false

## Metrics

| set | Precision | Recall | F1 |
|---|---:|---:|---:|
| macro | 0.169382 | 0.171591 | 0.170479 |
| micro | 0.143328 | 0.118314 | 0.129625 |

## Usage and identity

- formal output average: 1.987
- provider/API attempts: 10107/20467
- provider HTTP attempts: 10019
- Flash attempts: 924
- model tokens: 10157290
- stage attempts (augmenter/evolver/ranker): 922/927/924
- stage tokens (augmenter/evolver/ranker): 521978/4462819/0
- unknown usage attempts: 0
- latency p50/p95 (ms): 49528/88817
- cache reuse: 619
- system SHA-256: `77286935cbd799b50c2922f4e7fc376310f3b84d9f978a50b4b8a82bd37305f2`
- config SHA-256: `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13`
- data SHA-256: `7d8c7f59b289a54912c38cf204d16dbfec14ca35de850b9978b4051ad43a8b36`
- scorer SHA-256: `af56b1d88fb0c8ffceec2c3269ef97652380c78b1fe7943c40cc8dbc0fa87902`
- runtime fingerprint: `9a3518c52d66d6445c20e84c3a566210ecdc22641bf7201813344dc0887faf13`
- raw/crawler Recall: 0.5847384187190012/0.5847384187190012
- raw R@20/50/100: 0.2279968203916424/0.3149407676106705/0.40936318266415356
- crawler R@20/50/100: 0.2279968203916424/0.3149407676106705/0.40936318266415356

## Failure semantics

Infrastructure failures are excluded from the quality denominator and retain null metrics.
