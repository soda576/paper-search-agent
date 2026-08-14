# Development candidate review

> Claude AI evidence audit completed; the user confirmed all 34 cases on
> 2026-07-24.

This checklist records an AI evidence audit of
`development_case_candidates.jsonl`. Checking a row means Claude opened the
primary source and found that its title, date, venue and abstract support every
condition in the proposed query. The user subsequently completed the final
confirmation, so all checked rows were promoted to `benchmark_cases.jsonl`
with `verified_by: human`.

## Chinese (13)

- [x] `zh-vit-2020` — [primary source](https://arxiv.org/abs/2010.11929)
- [x] `zh-simclr-2020` — [primary source](https://arxiv.org/abs/2002.05709)
- [x] `zh-dino-2021` — [primary source](https://arxiv.org/abs/2104.14294)
- [x] `zh-mae-2021` — [primary source](https://arxiv.org/abs/2111.06377)
- [x] `zh-swin-2021` — [primary source](https://arxiv.org/abs/2103.14030)
- [x] `zh-detr-2020` — [primary source](https://arxiv.org/abs/2005.12872)
- [x] `zh-unet-2015` — [primary source](https://arxiv.org/abs/1505.04597)
- [x] `zh-yolo-2015` — [primary source](https://arxiv.org/abs/1506.02640)
- [x] `zh-nerf-2020` — [primary source](https://arxiv.org/abs/2003.08934)
- [x] `zh-latent-diffusion-2021` — [primary source](https://arxiv.org/abs/2112.10752)
- [x] `zh-graphsage-2017` — [primary source](https://arxiv.org/abs/1706.02216)
- [x] `zh-wav2vec2-2020` — [primary source](https://arxiv.org/abs/2006.11477)
- [x] `zh-whisper-2022` — [primary source](https://arxiv.org/abs/2212.04356)

## English (13)

- [x] `en-ddpm-2020` — [primary source](https://arxiv.org/abs/2006.11239)
- [x] `en-rag-2020` — [primary source](https://arxiv.org/abs/2005.11401)
- [x] `en-t5-2019` — [primary source](https://arxiv.org/abs/1910.10683)
- [x] `en-gpt3-2020` — [primary source](https://arxiv.org/abs/2005.14165)
- [x] `en-human-preferences-2017` — [primary source](https://arxiv.org/abs/1706.03741)
- [x] `en-instructgpt-2022` — [primary source](https://arxiv.org/abs/2203.02155)
- [x] `en-sbert-2019` — [primary source](https://arxiv.org/abs/1908.10084)
- [x] `en-colbert-2020` — [primary source](https://arxiv.org/abs/2004.12832)
- [x] `en-dpr-2020` — [primary source](https://arxiv.org/abs/2004.04906)
- [x] `en-fid-2020` — [primary source](https://arxiv.org/abs/2007.01282)
- [x] `en-xgboost-2016` — [primary source](https://arxiv.org/abs/1603.02754)
- [x] `en-alphafold-nature-2021` — [primary source](https://www.nature.com/articles/s41586-021-03819-2)
- [x] `en-biobert-2019` — [primary source](https://arxiv.org/abs/1901.08746)

## Mixed language (8)

- [x] `mixed-clip-2021` — [primary source](https://arxiv.org/abs/2103.00020)
- [x] `mixed-lora-2021` — [primary source](https://arxiv.org/abs/2106.09685)
- [x] `mixed-sam-2023` — [primary source](https://arxiv.org/abs/2304.02643)
- [x] `mixed-llama-2023` — [primary source](https://arxiv.org/abs/2302.13971)
- [x] `mixed-cot-2022` — [primary source](https://arxiv.org/abs/2201.11903)
- [x] `mixed-dpo-2023` — [primary source](https://arxiv.org/abs/2305.18290)
- [x] `mixed-blip2-2023` — [primary source](https://arxiv.org/abs/2301.12597)
- [x] `mixed-flamingo-2022` — [primary source](https://arxiv.org/abs/2204.14198)

## Promotion record

Reviewer: Claude AI audit

Review date: 2026-07-24

Human confirmer: project owner

Human confirmation date: 2026-07-24

Rejected case IDs and reasons: None after the evidence-bounded corrections below.

## Corrections made during the AI audit

- `mixed-clip-2021`: removed `CLIP` from the query because that abbreviation
  does not appear in the arXiv title, abstract or metadata. The revised query
  retains only the supported year, natural-language supervision, image-text
  pre-training and zero-shot transfer conditions.
- `mixed-sam-2023`: removed the complete paper title `Segment Anything` from
  the query and added the supported 2023 condition so that the task remains
  discriminative.
- `en-biobert-2019`: removed the unsupported claim that the abstract names
  PubMed abstracts and PMC full-text articles. The revised query uses only the
  abstract-supported year, BERT adaptation, large-scale biomedical corpora and
  reported gains on named entity recognition, relation extraction and question
  answering.

All 34 source URLs were accessible on 2026-07-24. No candidate paper ID or
source duplicates another candidate or any paper in `benchmark_cases.jsonl`.
