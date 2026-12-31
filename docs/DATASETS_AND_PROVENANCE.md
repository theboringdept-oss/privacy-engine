# Datasets, Provenance & Reproducibility (`v0.3.0a1`)

This document tracks **every dataset** used to train and evaluate Privacy Engine
`0.3.0a1` — exact repository IDs, pinned commit SHAs, licenses, exclusions,
anti-leakage checks, and commands to download or rebuild the entire benchmark.

Machine-readable manifest: [`../benchmarks/dataset_manifest.json`](../benchmarks/dataset_manifest.json).

> **Download the 8 Benchmark Panels from Hugging Face**
>
> All 8 held-out evaluation panels (**2,585 English documents**, **9,677 gold
> spans**, ~2.3 MB total) are packaged as a single open-licensed evaluation suite:
> **[`TheBoringDept/privacy-engine-eval-v0.3`](https://huggingface.co/datasets/TheBoringDept/privacy-engine-eval-v0.3)**
> *(public release; 8 panel JSONL files frozen at commit
> `c04e1535f9d7d343b611977d5aee7614442ed8aa`, zero token required).*
>
> **Important:** Every model and dataset in `TheBoringDept` stays separated from
> training — no document in Panels A–H was ever used for training or threshold
> calibration.

---

## 1. Training Datasets (Permissive Licenses Only)

All Phase 5 and Phase 5.5 models (`nano`, `mini`, `base`, `pro` — formerly
`nano-v4-i8`, `base-electra-v3-i8`, `base-ettin-17m-v3-i8`,
`base-ettin-32m-v2-i8`) were trained strictly on permissively licensed public
English sources so the released models remain friendly for commercial and
open-source use:

| Source | Repository / Origin | Pinned Revision | License (Declared) | Split Used | Role |
|---|---|---|---|---|---|
| **OpenPII 1.5M** | [`ai4privacy/pii-masking-openpii-1.5m`](https://huggingface.co/datasets/ai4privacy/pii-masking-openpii-1.5m) | `a785eb528e28be2693c3718a27e066970de5dadb` | Declared CC BY 4.0 | EN `train` | General names, emails, phones, addresses, IDs |
| **Nemotron-PII** | [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII) | `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed` | CC BY 4.0 | `train` | Business/enterprise prose, orgs, structured IDs |
| **Gretel PII EN v1** | [`gretelai/gretel-pii-masking-en-v1`](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1) | `e06eb1499ca8d54470f085021cd8e54f9efac7fd` | Apache-2.0 | `train` | Diverse synthetic English documents |
| **Gravitee PII Detection** *(3 subsets only)* | [`gravitee-io/pii-detection-dataset`](https://huggingface.co/datasets/gravitee-io/pii-detection-dataset) | `c90469d2e6033ae0d94eccb17f9da15ad5d67b0f` | Apache-2.0 | Subsets: `DataikuNLP/kiji-pii-training-data`, `urchade/synthetic-pii-ner-mistral-v1`, `beki/privy` | API/chat/enterprise diversity (**`gretelai` finance subset explicitly excluded**) |
| **Tamarillo Agent PII** | [`Tamarillo/agent-pii-secrets-2026`](https://huggingface.co/datasets/Tamarillo/agent-pii-secrets-2026) | `6aff3d2484475f14b6cbb633308b083153d1a5e4` | Apache-2.0 | `qwen3` train split | Agent tool calls, JSON, API keys & secrets *(Phi-4 OOD test held out in Panel F)* |
| **PII-TRACE** | [`perplexity-ai/PII-TRACE`](https://huggingface.co/datasets/perplexity-ai/PII-TRACE) | `1c3eb67bbd43e8571b4433a9d3d76271f9970eb9` | MIT | `train` | Multi-turn reasoning / agentic PII traces |
| **Real Zero-PII Prose** (`5,067` screened docs) | [`training/fetch_clean_prose.py`](../training/fetch_clean_prose.py) | Fetched 2026-12-31 | PSF-2.0, MIT, Apache-2.0, BSD-3-Clause, IETF RFCs | Train-only sources (`rfc_train`, `rust-lang/book`, `fastapi/fastapi`, `numpy/numpy`, Python 3.12 stdlib, [`HuggingFaceTB/cosmopedia-100k`](https://huggingface.co/datasets/HuggingFaceTB/cosmopedia-100k) @ `8fdb6dada238c1d46dd8cf61da2fb4f9c36f654d`) | Teaches models to leave normal technical & everyday prose untouched |
| **Synthetic & Operational Hard Negatives** | [`training/data.py`](../training/data.py) | In-repo | Apache-2.0 | Generated (disjoint seed/vocab from Panel C) | Versions, software licenses, hashes, SKUs, UI labels (no dates/times/IPv4s) |

### Base Pretrained Encoders (Tier 2 Only)

| Model Family (Scale) | Base Checkpoint | License |
|---|---|---|
| `mini` (`13.5M`) | [`google/electra-small-discriminator`](https://huggingface.co/google/electra-small-discriminator) (`refs/pr/2`, safetensors) | Apache-2.0 |
| `base` (`16.9M`) | [`jhu-clsp/ettin-encoder-17m`](https://huggingface.co/jhu-clsp/ettin-encoder-17m) (`refs/pr/5`, safetensors, cased ModernBERT) | MIT |
| `pro` (`32.1M`) | [`jhu-clsp/ettin-encoder-32m`](https://huggingface.co/jhu-clsp/ettin-encoder-32m) (`refs/pr/3`, safetensors, cased ModernBERT) | MIT |
| `nano` (`3.5M`) | Trained from scratch (`training/model.py`, dilated `large_v2` CNN) | Apache-2.0 |

---

## 2. Datasets Explicitly Excluded from Training

| Dataset / Source | Reason Excluded |
|---|---|
| `gretelai/synthetic_pii_finance_multilingual` | Reserved strictly as unseen out-of-distribution **Panel B** (including stripping the matching 25,948 rows inside `gravitee-io/pii-detection-dataset`). |
| `CC BY-NC` / `CC BY-NC-ND` PII datasets | Excluded to keep our weights and training pipeline free of non-commercial or no-derivatives restrictions. |
| `cisco_0` parquet | Excluded because it omits `person` and `organisation` annotations (would teach false negatives on names/orgs). |
| All `Panel H` clean sources (`pallets/flask`, `scikit-learn`, holdout RFCs, holdout Python stdlib pages) | Reserved strictly for unseen clean-preservation testing (**Panel H**). |

---

## 3. Held-Out Benchmark Suite — 8 Panels (`2,585` Docs, `9,677` Spans)

Every single system — ours and every competitor — is scored on the **exact same
frozen JSONL files** (exact SHA-256 digests recorded in
[`../benchmarks/dataset_manifest.json`](../benchmarks/dataset_manifest.json)):

| Panel | File | Docs | Gold Spans | What It Tests | Source & License |
|---|---|---:|---:|---|---|
| **A** *(in-dist)* | `panel_a_indist.jsonl` | 500 | 4,075 | General English emails, forms, business docs | 250 `ai4privacy/pii-masking-openpii-1.5m` EN `val` (CC BY 4.0) + 250 `nvidia/Nemotron-PII` `test` (CC BY 4.0) |
| **B** *(OOD finance)* | `panel_b_gretel.jsonl` | 500 | 2,585 | Unseen finance & banking prose (heavy org/name mix) | [`gretelai/synthetic_pii_finance_multilingual`](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual) @ `7b844d16738527a04264f50214cb426a4cea0897` (`English_test`, Apache-2.0) |
| **C** *(synthetic clean)* | `panel_c_clean.jsonl` | 200 | 0 | Tricky capitalized product names, statuses & UI labels | Generated by `benchmarks/eval_suite.py` (Apache-2.0, disjoint from train) |
| **D** *(hard)* | `panel_d_hard.jsonl` | 240 | 700 | Subtle spans, initials, unusual phone variants & hard negatives | [`aitrainingdatabroker/pii-span-benchmark-hard`](https://huggingface.co/datasets/aitrainingdatabroker/pii-span-benchmark-hard) @ `afc86eacc25339c8da2c0aefdff0712fae84484d` (CC BY 4.0) |
| **E** *(UK/US CEE)* | `panel_e_cee.jsonl` | 400 | 623 | Chat, noisy text & UK/US English (`161` US / `239` UK) | [`flowxai/cee-pii-bench`](https://huggingface.co/datasets/flowxai/cee-pii-bench) @ `84ee883574624e6fde2f81932da187f59b3253e4` (Apache-2.0) |
| **F** *(agentic OOD)* | `panel_f_agent.jsonl` | 350 | 1,694 | AI agent tool calls, MCP JSON, API keys & secrets | 250 `Tamarillo/agent-pii-secrets-2026` Phi-4 OOD test (Apache-2.0) + 100 [`weio-ops/pii-and-secret-redaction-eval-100`](https://huggingface.co/datasets/weio-ops/pii-and-secret-redaction-eval-100) @ `2a57ba9ade2ca39ae137fc40d6e488bd1d8f511e` (MIT) |
| **G** *(real clean)* | `panel_g_real_clean.jsonl` | 95 | 0 | Everyday benign prose & hard negatives | 12 `pii-span-benchmark-hard` negs + 24 `weio` negs + 8 [`Pranshurs/ylemis-india-pii-benchmark`](https://huggingface.co/datasets/Pranshurs/ylemis-india-pii-benchmark) @ `dafb239bab71cd336549de70d3328afc5a1cb652` `en-IN` benign (CC0 1.0) + 51 `privacy-engine` doc paragraphs |
| **H** *(fresh tech clean)* | `panel_h_fresh_clean.jsonl` | 300 | 0 | Real unseen technical prose (zero PII, zero training overlap) | 80 disjoint IETF RFCs + 75 `pallets/flask` (BSD-3-Clause) + 75 `scikit-learn` (BSD-3-Clause) + 70 hash-disjoint Python 3.12 stdlib docs (PSF-2.0) |

---

## 4. Anti-Leakage & Known Overlap Disclosures

- **Exact & near-duplicate deduplication:** Before sampling `train`, `dev`, or
  `cal`, every training pipeline excludes **all SHA-256 text digests** from
  Panels A–H and runs deterministic `zlib.crc32` 64-hash LSH MinHash
  near-duplicate filtering (`threshold=0.75`). In Phase 5.5, this dropped `206`
  overlapping training rows for `nano`, `142` for `base`, and `91` for `mini` /
  `pro`.
- **Dual-model screening of real zero-PII prose:** Every paragraph added by
  `fetch_clean_prose.py` passed length/English checks, zero URL/`@`/code/author
  filters, zero `high_precision_rules` hits, zero date/time strings, and
  dual-model consensus screening (`base-electra-v2-i8` AND `base-ettin-32m-i8`
  not both flagging strict PII `>= 0.70`).
- **Known benchmark disclosures (reported openly):**
  1. **`gravitee-io/bert-small-pii-detection` Panel B overlap:** Gravitee's
     published training mix includes `gretelai/synthetic_pii_finance_multilingual`
     (Panel B's upstream source — 25,948 rows), which we explicitly excluded
     from our training sets.
  2. **12-doc Panel D / G overlap:** `panel_d_hard.jsonl` and
     `panel_g_real_clean.jsonl` share 12 exact hard-negative rows (verified by
     SHA-256).
  3. **Base-model pre-QAT Phase 5 note:** Earlier Phase 5 `base-ettin-17m-v2`
     epochs 1–2 ran before swapping Python's salted `hash()` for `zlib.crc32` in
     MinHash shingling; all Phase 5.5 runs used deterministic `crc32` across
     every epoch, and all Panel A–H digests were excluded on every run.
  4. **Competitor runtime fairness:** Heavy Hugging Face competitors were
     evaluated with their default PyTorch CPU runtime; Apache-2.0 `OpenMed`
     44M/184M/434M models were *also* exported to ONNX INT8 via
     [`../benchmarks/export_competitors_onnx.py`](../benchmarks/export_competitors_onnx.py)
     so both full accuracy and quantized CPU trade-offs are transparent.

---

## 5. How to Download or Reproduce

### Option A — Download the frozen 8-panel suite from Hugging Face

```sh
# Public dataset on Hugging Face — no token required.
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='TheBoringDept/privacy-engine-eval-v0.3',
    repo_type='dataset',
    local_dir='local/eval/panels_hf',
)
"
```

### Option B — Rebuild Panels A–H from scratch

```sh
python -B benchmarks/eval_suite.py --build-panels
python -B -m training.fetch_clean_prose
```

### Option C — Re-run isolated subprocess scoring & regenerate charts

```sh
# Evaluate any JSON list of system specs (1 isolated subprocess per system)
python -B benchmarks/eval_suite.py --specs local/eval/p55_ours_specs.json --out local/eval/phase55_results.json

# Regenerate all 4 SVG visuals under docs/assets/ directly from saved eval JSONs
python -B benchmarks/generate_charts.py
```

Our harness reports **released-document** span coverage (`mSpan`, excluding
withheld docs from the denominator) alongside withhold rates and **all-document**
critical coverage (`mCrit`, where blocked docs count as non-exposed), so refusing
to answer can never disguise missed entities. See
[`../benchmarks/RESULTS.md`](../benchmarks/RESULTS.md) for the complete scored
tables.
