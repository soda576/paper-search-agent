# External evaluation datasets

This directory stores metadata only. Raw upstream datasets live under
`data/evaluation-external/`, which is ignored by Git and must not be redistributed.

## Authoritative source hierarchy

1. Organizer public set: official public-stage comparison; add its adapter only when released.
2. Organizer hidden set: inaccessible final evaluation; never download or tune on it.
3. PaSa and AstaBench: external reference benchmarks; preserve their original splits.
4. Local 40/20 set: smoke and engineering regression only; no primary experiments.

The 24 planning cases report contract accuracy separately from retrieval F1.

## Public benchmark development policy

- Tune and compare the competition pipeline on AutoScholarQuery dev.
- Run AutoScholarQuery test and RealScholarQuery test only after freezing the
  current candidate configuration.
- Preserve all upstream splits and record the local evaluation role separately.
- RealScholarQuery test is historically exposed by B4/B5 and must not be called
  an untouched holdout.
- AstaBench validation is auxiliary and does not block PaSa development.
- AstaBench test remains frozen under its upstream gated terms.
- Keep existing local cases and historical reports, but do not expand, relabel, or
  use the local 40/20 split for primary metrics.
- The competition document calls PaSa and AstaBench reference datasets. They are
  not the organizer public scoring set unless the organizer explicitly says so.
- Gold IDs, answer titles and scorer outputs remain offline-only and must never
  enter runtime state, prompts, actions or stopping.

## AstaBench paper finder

- Source: `allenai/asta-bench`
- Pinned revision: `282834d58c0e9fcdee80caad6d9ae8110b672e51`
- Access status: downloaded on 2026-07-23
- Terms: gated Ai2 terms in the upstream README apply. In particular, test data must
  not be used for training, fine-tuning, or development, and the dataset must not be
  redistributed.
- Intended use:
  - `validation_2025_05.json`: external validation only
  - `test_2025_05.json`: frozen final external evaluation only

Download after accepting the upstream terms and running `hf auth login`:

```bash
hf download allenai/asta-bench \
  --repo-type dataset \
  --revision 282834d58c0e9fcdee80caad6d9ae8110b672e51 \
  --local-dir data/evaluation-external/astabench
```

There are now two intentionally separate adapters:

- `load_astabench_paper_finder` is the legacy exact-ID diagnostic. It only emits
  cases with explicit Semantic Scholar Corpus IDs from `known_to_be_good` or
  `corpus_ids`. It must not be described as the official AstaBench score.
- `load_astabench_official_cases` preserves all semantic relevance criteria and
  metadata/specific-paper labels. It supports the official task contract and
  keeps all 66 validation rows and all 267 frozen test rows.

The official-compatible output path emits numeric Semantic Scholar Corpus IDs,
ranked source evidence, at most 250 papers, and applies the AstaBench
`inserted_before=2025-06-01` boundary at the precision available in our current
paper metadata. Full official scoring still requires AstaBench/InspectAI,
`ASTA_TOOL_KEY`, and the scorer model credentials.

Observed counts at the pinned revision:

| Upstream split | Source rows | Adapted cases | Reported issues |
| --- | ---: | ---: | ---: |
| validation | 66 | 27 | 39 |
| test | 267 | 120 | 147 |

The normalizer reference file has SHA-256
`63d2e10859ae29222bf1a698183ef334514358b06f8e032be60126a248576200`.

## PaSa AutoScholarQuery dev

- Source: `CarlanLark/pasa-dataset`
- Requested file: `AutoScholarQuery/dev.jsonl`
- Pinned revision: `232428b0c867268c3b8ded90db4d98c1b30501d6`
- Access status: downloaded on 2026-07-30
- License: not declared by the upstream source at the pinned revision
- Intended use: primary development, ablation and module-promotion dataset
- SHA-256: `d211a33f8171bd847331a34b0b4ea98e3ce06f2b1d64ff3f35b633407cb1d082`

Observed at the pinned revision: 1,000 source rows, unique `qid` values, and a
non-empty `answer_arxiv_id` on every row. The adapter emits only
`external_validation` cases. The raw file remains under the ignored
`data/evaluation-external` directory and is not committed.

Download only the pinned dev file with:

```bash
hf download CarlanLark/pasa-dataset AutoScholarQuery/dev.jsonl \
  --repo-type dataset \
  --revision 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --local-dir data/evaluation-external/pasa
```

## PaSa AutoScholarQuery test

- Source: `CarlanLark/pasa-dataset`
- Requested file: `AutoScholarQuery/test.jsonl`
- Pinned revision: `232428b0c867268c3b8ded90db4d98c1b30501d6`
- Access status: downloaded and frozen for the final public-test run
- License: not declared by the upstream source at the pinned revision
- Intended use: `frozen_public_test`; if its results guide a later version,
  that version must report `test_guided=true`
- SHA-256: `7d8c7f59b289a54912c38cf204d16dbfec14ca35de850b9978b4051ad43a8b36`

The frozen file contains 1,000 rows. It has already been consumed by the final
test run, so it is no longer a blind split for later algorithm selection.
Do not download train, paper_database, models, PDFs or full text.

```bash
hf download CarlanLark/pasa-dataset AutoScholarQuery/test.jsonl \
  --repo-type dataset \
  --revision 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --local-dir data/evaluation-external/pasa
```

## PaSa RealScholarQuery

- Source: `CarlanLark/pasa-dataset`
- Requested file: `RealScholarQuery/test.jsonl`
- Pinned revision: `232428b0c867268c3b8ded90db4d98c1b30501d6`
- Access status: downloaded on 2026-07-23
- License: not declared by the upstream source at the pinned revision
- Intended use: `historically_exposed_test`; freeze the current version before
  running it, but do not describe it as an untouched holdout
- SHA-256: `b3b570411ce2399ce4ea145ba9b2d3d0048b248030edeeb44ba95a7e9dc575c2`

Observed at the pinned revision: 50 source rows, with unique `qid` values and an
`answer_arxiv_id` on every row. The adapter preserves each `qid`, emits only
`external_test` upstream cases, and reports missing or invalid arXiv labels as
validation issues instead of inventing a relevance label. Runners must attach
the separate local evaluation role; they must not rewrite the upstream split.
The current frozen version uses `test_guided=false`; any later version modified
after seeing these results must use `test_guided=true`.

Download the pinned file with:

```bash
hf download CarlanLark/pasa-dataset RealScholarQuery/test.jsonl \
  --repo-type dataset \
  --revision 232428b0c867268c3b8ded90db4d98c1b30501d6 \
  --local-dir data/evaluation-external/pasa
```
