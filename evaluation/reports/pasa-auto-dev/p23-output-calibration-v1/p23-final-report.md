# P23 F1-aware output calibration — final report

Date: 2026-08-04
Scope: frozen P15R records, fresh gold-free dev100 retrieval, and one conditional
competition-runtime integration. No test split, Auto/Real/Asta benchmark test,
new paper Provider type, new Serper increment, or remote Git operation was used.
The historical P23 run contains 846 retrieval-provider actions; P23.1 adds none.

## Offline corrections and configuration

P23-0 corrected the P22 three-layer accounting. A 20-item Ranker input is not
claimed as a Raw@50/100 pool; unavailable raw layers are `null`. The corrected
P22 artifacts are `p22-scoring-erratum.json` and `.md`.

P23-1 evaluated fixed K=1..10 and the gold-free runtime candidates fixed K=1/2/3/5,
score thresholds, largest score gaps, and threshold-then-gap configurations with
qid-hash five-fold CV. The frozen old-dev100 selection was `largest_gap_g10`, with
CV macro-F1 improvement `+0.033775` over fixed K=2; this configuration was chosen
before reading fresh labels and is recorded in `old-dev100-k-sweep-v2.json`.

The fresh selection contains 100 qids, has zero overlap with the frozen P14 split,
and records source SHA-256
`d211a33f8171bd847331a34b0b4ea98e3ce06f2b1d64ff3f35b633407cb1d082`.

## Fresh dev100 result

All 100 fresh cases were processed serially through E1 → E2 → E3 retrieval →
stable-ID deduplication → P15R. The gold-free freeze is
`data/evaluation-snapshots/p23-output-calibration-v1/fresh-dev100-freeze.json`;
the post-freeze budget-exhaustion audit is retained separately as
`fresh-dev100-freeze-v2.json` and is not used for quality scoring.

| policy | macro Precision | macro Recall | macro F1 |
|---|---:|---:|---:|
| formal P15R Top-5 | 0.066146 | 0.182789 | 0.085658 |
| fixed K=2 | 0.137153 | 0.157485 | 0.131308 |
| largest gap ≥10 | 0.166667 | 0.157485 | 0.144502 |

The promoted policy has 96/100 quality-eligible cases. Relative to Top-5 it has
F1 `+0.058844`, higher precision, and recall `0.157485` (above the 80% relative
recall floor). The four isolated failures (three runner validation records and
one Ranker ID-set failure) are below the systemic-failure threshold and remain in
the per-case audit; they are not converted to zero recall.

All fresh-dev gates therefore pass. The full scorer output is
`fresh-dev100-report-v2.json`; it contains labels only in this post-freeze report,
never in the live input or model request path.

## Accounting and recovery audit

The append-only ledger is `data/evaluation-snapshots/p23-output-calibration-v1/p23-attempt-ledger.jsonl`.
The final persisted usage is 350 Flash attempts, 1,963,685 charged Flash tokens,
846 retrieval-provider actions, and one active started claim left by the manually
interrupted first runner. Started claims are charged and are not replayed. The
first runner's 20 serialization failures, repaired retry artifacts, and the later
budget-exhaustion freeze are all retained; no evidence was deleted or overwritten.

The batch lock is held across the entire live run. Provider and model requests are
serial, and every claim is atomically appended before the request. Completed P15R
input fingerprints use the persistent cache; active/completed claims are never
requested again.

## Runtime decision

Because all fresh-dev gates pass, competition mode now applies the frozen
`largest_gap_g10` prefix to completed P15R responses. Deterministic P15R fallback
responses remain the formal Top-5 fallback, so ordinary failures do not shorten
the safety path. No holdout/test evaluation was run and no tuning followed the
fresh dev result.

The next entry is a separately authorized frozen-test decision; no additional
model call is implied by this report.

## P23.1 zero-call audit closure

P23.1 made no Flash, Serper, or paper-Provider requests. The earlier P23 live run
did contain 846 retrieval-provider actions; the accurate statement is that it
introduced no new Provider type or Serper increment, and did not run benchmark
test splits. The one interrupted Flash claim for `AutoScholarQuery_dev_425` was
closed by an append-only `abandoned` terminal event with no fabricated response
or usage; the final ledger is `active=0`, with the original `started` event
retained.

The dynamic policy now updates formal/additional IDs, policy, and `runtime_output_k`
together. Missing scores and deterministic fallback responses preserve the P15R
Top-5 path. The explicit promotion gate is dynamic F1 minus fixed Top-2 F1 at
least `+0.005`; observed delta is `+0.013194`.

The quality table remains conditional on 96 eligible cases. Three infrastructure
cases are unavailable because no candidate pool was frozen; one ID-set failure has
a reconstructable deterministic fallback with zero final metrics. A deployment-
inclusive diagnostic therefore scores 97/100 cases (three unavailable): the
`largest_gap_g10` macro P/R/F1 is `0.164949/0.155862/0.143013`. This is an audit
diagnostic, not a replacement for the conditional 96-case result.
