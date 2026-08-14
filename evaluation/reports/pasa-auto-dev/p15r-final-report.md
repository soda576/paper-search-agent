# P15R final report — official DeepSeek thinking disablement

## Scope, preservation and frozen retrieval baseline

P15R starts from local P15 harness commit `b4454664c8c2a122049931ac4c6ff76f7304c35a`.
That commit, its truncation diagnostics, all P15 failure attempts, and the frozen
E3/P14-derived candidate pools remain unchanged.  P15R writes only to the new,
ignored snapshot root `data/evaluation-snapshots/pasa-auto-dev-p15r-v1`.

Only P15 Ranker, Judge v3 and the P15 diagnostic request changed: every request
uses `deepseek-v4-flash`, `temperature: 0`, and
`thinking: {"type":"disabled"}`.  P15R does not send `enable_thinking` or
`reasoning_effort`.  Frozen E1/E2/E3 Router/Evolver calls were not changed or
rerun.  No provider retrieval, test split, Auto/Real test, Asta run, Pro model,
full text, push or merge occurred.

The retrieval pool is still frozen E3: global Raw/Crawler Recall `0.6457`,
Recall@20/50/100 `0.3023 / 0.3688 / 0.4068`, and the original P15 baseline
macro P/R/F1 `0.0103 / 0.4068 / 0.0198`.  P15R only chooses a final subset;
it does not change raw-pool coverage.

## Provider diagnosis and preflights

| step | result |
| --- | --- |
| `dev_217`, fixed five-candidate Judge-v2 diagnostic | HTTP 200, `stop`, Flash model, complete v2 JSON schema, no reasoning content |
| diagnostic tokens / latency | 2,167 prompt + 851 completion / 4,990 ms |
| Ranker preflight (`283`, `217`, `323`, `418`, `183`) | 5/5 canonical success, 30,835 tokens, 22,542 ms |
| Judge-v3 preflight (`283`, `217`, `323`) | 3/3 canonical success, 9,891 tokens, 16,289 ms |

The diagnostic audit is
`p15r-output-diagnostic-v1/AutoScholarQuery_dev_217.json`; it contains only a
redacted response head/tail.  This directly reverses P15's old observation:
there is no `reasoning_content`, and the same five-candidate protocol finishes
inside a 2,000-token cap.

The new configuration fingerprint is
`62461b4679392c404c19175c8d25253cdea50e6548fca076b1cc0f2aaa09c7dd`.

## Offline quality comparison

All following metrics use the PaSa title scorer **offline only**, after model
snapshots were complete.  Gold IDs, gold titles and the scorer were never sent
to a model request, SearchState, prompt, ranker input, judge input or stop
condition.  The selected output uses title aliases fused by the existing P14
derived pool.

| split / policy | eligible | macro P | macro R | macro F1 | mean outputs |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev20 E3 | 20 | 0.008158 | 0.264524 | 0.015569 | 100.00 |
| dev20 Ranker Top-5 | 20 | 0.066667 | 0.156429 | 0.077857 | 5.00 |
| dev20 paired E3 | 15 | 0.009543 | 0.297143 | 0.018154 | 100.00 |
| dev20 paired Ranker Top-5 | 15 | 0.088889 | 0.208571 | 0.103810 | 5.00 |
| dev20 Ranker + Judge | 15 | 0.064815 | 0.218095 | 0.085812 | 6.80 |
| dev60 E3 | 60 | 0.009573 | 0.363313 | 0.018367 | 100.00 |
| dev60 Ranker Top-5 | 60 | 0.101667 | 0.240794 | 0.126669 | 5.00 |
| dev60 paired E3 | 44 | 0.010032 | 0.392722 | 0.019254 | 100.00 |
| dev60 paired Ranker Top-5 | 44 | 0.110227 | 0.264719 | 0.137882 | 5.00 |
| dev60 Ranker + Judge | 44 | 0.078635 | 0.245238 | 0.107264 | 6.66 |
| holdout40 E3 | 40 | 0.010486 | 0.472083 | 0.020286 | 100.00 |
| holdout40 Ranker Top-5 | 40 | 0.105000 | 0.303333 | 0.138075 | 5.00 |

The three union policies were also evaluated from exactly the same Judge
snapshots; none exceeded Ranker Top-5.  Ranker Top-8 and Top-10 also lost to
Top-5 on dev20, dev60 and holdout40.  The single frozen P15R policy is therefore
**set-level Flash Ranker Top-5; Judge v3 disabled**.  The holdout40 comparison
was performed once after this policy was frozen and caused no subsequent tuning.

## Failure and cost semantics

The Ranker completed 100 canonical dev cases.  One first attempt (`dev_610`)
had an invalid ID set and recovered on its second bounded attempt.  Ranker
canonical traces total 584,723 tokens and 430,146 ms; p50/p95 request latency
is 4,250/4,921 ms.

Judge v3 completed 92 canonical four-candidate batches, but 36 bounded failed
attempts remain auditable: 19 `P15_SELECTOR_OUTPUT_INVALID`, 10
`P15_JUDGE_ID_SET_INVALID`, and 7 `P15_JUDGE_SCHEMA_INVALID`.  There were no
P15R reasoning-content, output-truncation, model-mismatch, credential or
provider-retrieval failures.  These are infrastructure/protocol failures, are
not quality zeros, and are excluded from paired Judge quality denominators.
The 92 successful Judge batches used 143,998 tokens and 227,986 ms; p50/p95
batch latency is 2,373/3,665 ms.  Failed Judge attempts have 27,911 recorded
tokens; parser-level failures whose old attempt records lack usage are reported
as unknown rather than zero.

Known P15R model consumption is 759,650 tokens, comprising the diagnostic,
canonical Ranker/Judge traces and recorded failed Judge attempts; it excludes
only the unrecorded usage of parser-level failed attempts.  No provider price
table is stored in the repository, so direct currency cost is intentionally not
invented.  All P15R calls are Flash calls and all retrieval API calls are zero.

## Frozen result and next boundary

P15R proves the prior truncation came from the obsolete `enable_thinking`
parameter, not a lack of Flash capability.  It also proves the Ranker has a
reproducible dev60 gain and an independently frozen holdout40 gain.  Judge v3
is disabled because it is both less accurate than paired Ranker Top-5 and has
16 dev60 infrastructure-failed cases.

This evidence is AutoScholarQuery dev60/holdout40 only.  It is not an
AutoScholarQuery test, RealScholarQuery test, Asta result or competition score.
Any such test, remote operation or algorithm revision remains a separate human
authorization boundary.
