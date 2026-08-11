# Measuring Resource-Shared Evaluation Loops in Entity-Level Machine Translation

Replication material for *"When the Knowledge Base Becomes the Gold Standard: Measuring
Resource-Shared Evaluation Loops in Entity-Level Machine Translation."*

Bae Jinhyung · Kil Dain · Oh Seongmin · Lee Seungmin
Hankuk University of Foreign Studies — Team Malmoi

> **Status: pre-submission.** The paper is under preparation; author order is not yet final.

---

## What is here

| Directory | Contents |
|---|---|
| `code/` | Evaluation, scoring and statistics scripts |
| `outputs/` | **Raw model outputs — 4 models x 3 conditions, 4,576 records** |
| `ids/` | Document identifiers for both evaluation sets (600 ids) |
| `gold/` | Injection-side answer key and reading-provenance (ETS-REF) decisions |
| `figures/` | Figures 1-3 (SVG) and the script that generates them |

The raw outputs are the point of this release. With them you can re-score and re-analyse the
results **without holding the source corpus and without a GPU**.

## What is not here, and why

The *Seungjeongwon Ilgi* source text, its modern Korean translation, and the expert person-name
annotations belong to the **National Institute of Korean History (NIKH)**. Redistributing them is
not ours to grant, so this repository ships **identifiers instead of text**. Omitted:

- source text and human translation for both evaluation sets (600 document pairs);
- the `idx_person` expert annotation spans used to build the scoring gold;
- the few-shot exemplars, which are verbatim excerpts of the human translation — they are
  referenced by document id;
- the person-name knowledge base, pending confirmation of its licensing terms. Scripts that read
  it will need it supplied locally.

Two consequences for the released outputs:

1. The `reference` field (human translation) was **removed from every record** — 6,784 in total.
2. Where a model **copied the source instead of translating it**, runs of 8 or more Han characters
   are replaced by `⟨cjk-run:N⟩` and the record carries `source_echo_masked`. This affects 189
   records, overwhelmingly from the weakest model (Qwen3-4B: 161 of them). Entity scoring is
   unaffected, since it matches Korean readings. That the weak model echoes its input at this rate
   is itself one of the observations in the paper.

## Reproducing

```bash
pip install -r requirements.txt

# 1. Retrieve source text under your own access rights
python code/crawl_groundtruth_v2.py

# 2. Score the released outputs — no model inference needed
python code/score_model.py
python code/stats_all.py
```

To re-run inference instead, see `code/run_e1.py`. Results will not match ours exactly: the paper
documents a serving-layer change in the `gemma-4-26b-a4b-it` alias that altered output length
mid-study. **Version-less commercial aliases do not guarantee reproducibility even when the code is
preserved** — that is a finding, not an excuse.

## Two answer keys, deliberately separate

The paper turns on a distinction that is easy to collapse by accident:

- `gold/ner_gold_inject_*.json` — the **injection** key, built from SillokBERT-NER plus the KB.
  This is what a deployed archive can actually construct.
- the **scoring** key, rebuilt by `code/crawl_groundtruth_v2.py` from NIKH expert tags.

`code/run_e1.py` asserts that injection reads only from the former. Injecting the scoring key would
make the two sets identical and the evaluation fully circular. In our earlier work this separation
arose by accident — a same-named file overwrote the injection key — and it is explicit here.

## Relation to the working repository

Development happened in a private repository containing NIKH material, which is why history does
not begin here. Reviewers needing to inspect that history may request access.

## Licence

Code is released under the MIT Licence. This does **not** extend to any NIKH material retrieved
using it; see `DATA_LICENSE.md`.
