# Evaluation Results (`privacy-engine` `0.3.0a1` · 19 Live Systems, Phases 1–5.5 + M3 Max External 8-Panel Run)

All live measurements below were executed on CPU-only hardware where every
system runs in its own fresh isolated subprocess so cold load CPU, Peak RSS, and
per-document CPU p50/p95 stay uncontaminated. No evaluation panel document was
used for training or threshold calibration.

> **Legend:** Systems marked **(Ours)** belong to `privacy-engine`. Competitors
> are third-party open-source baselines evaluated on the **exact same documents**
> using their default configurations (no custom deny-lists or task-specific tuning).
> Full dataset provenance, commit SHAs, licenses, and reproduction commands live in
> [`../docs/DATASETS_AND_PROVENANCE.md`](../docs/DATASETS_AND_PROVENANCE.md).

![CPU Speed vs. Overall PII Caught](../docs/assets/pareto_speed_vs_accuracy.svg)

![Leaving Safe Documents Untouched (Panel H)](../docs/assets/clean_text_preservation.svg)

### Explicit Model & Competitor Catalog

| Display Name | Param Scale / Former Name | Exact Model / Repository | Owner | License | Runtime Tested |
|---|---|---|---|---|---|
| **Privacy Engine `pro`** | `32.1M` *(was `base-ettin-32m-v2-i8`)* | [`TheBoringDept/privacy-engine-pro`](https://huggingface.co/TheBoringDept/privacy-engine-pro) | **Ours** | MIT + Apache-2.0 | ONNX INT8 (Py / Rust) |
| **Privacy Engine `base`** *(default)* | `16.9M` *(was `base-ettin-17m-v3-i8`)* | [`TheBoringDept/privacy-engine-base`](https://huggingface.co/TheBoringDept/privacy-engine-base) | **Ours** | MIT + Apache-2.0 | ONNX INT8 (Py / Rust) |
| **Privacy Engine `mini`** | `13.5M` *(was `base-electra-v3-i8`)* | [`TheBoringDept/privacy-engine-mini`](https://huggingface.co/TheBoringDept/privacy-engine-mini) | **Ours** | Apache-2.0 | ONNX INT8 (Py / Rust) |
| **Privacy Engine `nano`** | `3.5M` *(was `nano-v4-i8`)* | [`TheBoringDept/privacy-engine-nano`](https://huggingface.co/TheBoringDept/privacy-engine-nano) | **Ours** | Apache-2.0 | ONNX INT8 (Py / Rust) |
| OpenMed SuperClinical Small 44M | `44M` | [`OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1`](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1) | OpenMed | Apache-2.0 | PyTorch CPU (1t) & ONNX INT8 (1t) |
| OpenMed SuperClinical Base 184M | `184M` | [`OpenMed/OpenMed-PII-SuperClinical-Base-184M-v1`](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Base-184M-v1) | OpenMed | Apache-2.0 | PyTorch CPU (4t) & ONNX INT8 (1t) |
| OpenMed SuperClinical Large 434M | `434M` | [`OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1`](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1) | OpenMed | Apache-2.0 | ONNX INT8 (4t) |
| OpenMed privacy-filter-nemotron-v2 | ~`1.5B` MoE | [`OpenMed/privacy-filter-nemotron-v2`](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) | OpenMed | Apache-2.0 | PyTorch CPU (4t) |
| Gravitee BERT-Small PII\* | `29M` | [`gravitee-io/bert-small-pii-detection`](https://huggingface.co/gravitee-io/bert-small-pii-detection) (`model.quant.onnx`) | Gravitee.io | Apache-2.0 | Official ONNX INT8 (1t) |
| Microsoft Presidio (`en_core_web_lg`) | spaCy lg + rules | [`microsoft/presidio`](https://github.com/microsoft/presidio) (`presidio-analyzer 2.2.366`) | Microsoft | MIT | spaCy CPU (1t) |
| Isotonic DistilBERT v2 | `66M` | [`Isotonic/distilbert_finetuned_ai4privacy_v2`](https://huggingface.co/Isotonic/distilbert_finetuned_ai4privacy_v2) | Isotonic | CC BY-NC 4.0 | PyTorch CPU (1t) |
| Piiranha v1 *(17-type schema)* | `278M` | [`iiiorg/piiranha-v1-detect-personal-information`](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) | iii.org | CC BY-NC-ND 4.0 | PyTorch CPU (4t) |
| OpenAI Privacy Filter† | `1.5B` total / `50M` active | [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter) (`7ffa9a04`) | OpenAI | Apache-2.0 | Transformers CPU (4t) |
| Agnost PII† | `32M` (`ettin-32m`) | [`AgnostAI/agnost-pii`](https://huggingface.co/AgnostAI/agnost-pii) (`agnost-pii 0.5.2`) | Agnost AI | MIT | PyTorch CPU (1t) |
| Rizzo-PII `0.3B` *(Italian-first)*† | `308M` (`mmBERT-base`) | [`rizzoaiacademy/rizzo-pii-0.3B`](https://huggingface.co/rizzoaiacademy/rizzo-pii-0.3B) (`c21b36ac`) | Rizzo AI | MIT | PyTorch CPU (4t) |
| DataAnonymiser DARE *(gated)*† | `308M` (`mmBERT-base`) | [`DataAnonymiser/DARE`](https://huggingface.co/DataAnonymiser/DARE) (`09039ccd`) | DataAnonymiser | CC BY-NC 4.0 | PyTorch CPU (4t) |
| NVIDIA GLiNER-PII† | `~460M` (`GLiNER-large`) | [`nvidia/gliner-PII`](https://huggingface.co/nvidia/gliner-PII) (`bd23e8ef`) | NVIDIA | NVIDIA Open Model | GLiNER CPU (4t) |
| Fastino GLiNER2† | `~300M` (`GLiNER2`) | [`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) (`bb79244e`) | Fastino | Apache-2.0 | GLiNER2 CPU (4t) |
| LLMFusion GLiNER Sidecar† | `~290M` (`5-label`) | [`urchade/gliner_multi_pii-v1`](https://huggingface.co/urchade/gliner_multi_pii-v1) (`1fcf13e8`) | LLM Fusion / urchade | Apache-2.0 | GLiNER CPU (1t) |

\*`gravitee-io/bert-small-pii-detection` includes Panel B's upstream `gretelai/synthetic_pii_finance_multilingual` corpus in its published training mix; we explicitly excluded it from our training sets.
†Evaluated on Apple M3 Max CPU (macOS 26.6.2, Python 3.12.3); full run metadata persisted in [`m3max_external_8panel.json`](m3max_external_8panel.json).

---

## Live External 8-Panel Run (7 Systems · Apple M3 Max CPU · `2,585` Docs)

Persisted in [`m3max_external_8panel.json`](m3max_external_8panel.json). Evaluated at staging commit `783c2b6c87863f16872ad9ca9ecd4dec448ebd34` on frozen dataset `TheBoringDept/privacy-engine-eval-v0.3@c04e1535f9d7d343b611977d5aee7614442ed8aa` (`2,585` docs, `9,677` gold spans; all 8 files passed manifest SHA-256 checks).

| System (`pending_competitors.json`) | Peak RAM (MiB) | PII Caught (`mSpan`) | High-Risk (`mCrit`) | C / G / H Safe | A p50 (ms) | H p50 (ms) |
|---|---:|---:|---:|---|---:|---:|
| `dataanonymiser-dare-gated` *(CC BY-NC 4.0)* | 1,738.8 | **98.3%** | **99.6%** | 47.5% / 44.2% / 92.0% | 98.0 | 51.2 |
| `nvidia-gliner-pii` *(384-tok cap)* | 4,762.3 | 88.4% | 89.0% | 4.0% / 47.4% / 79.7% | 552.0 | 428.7 |
| `rizzo-pii-0.3b-it` *(Italian-first)* | 1,500.9 | 79.3% | 78.6% | 94.0% / 66.3% / 96.0% | 97.2 | 46.8 |
| `openai-privacy-filter` | 3,691.5 | 76.1% | 85.2% | 98.5% / 75.8% / 99.7% | 902.8 | 569.9 |
| `agnost-pii-pkg` (`agnost-pii 0.5.2`) | 738.7 | 75.4% | 92.0% | **100.0%** / **91.6%** / **100.0%** | 11.0 | 6.5 |
| `fastino-gliner2-pii-multi` | 4,448.7 | 75.1% | 72.0% | 37.0% / 60.0% / 64.7% | 241.5 | 155.8 |
| `llmfusion-gliner-multi-pii-v1` *(5-lbl, 384-tok)* | 3,559.1 | 54.2% | 9.6% | 8.5% / 57.9% / 57.3% | 146.3 | 77.5 |

**Run details & methodological notes:**
- **Hardware / OS:** Apple M3 Max CPU on macOS 26.6.2, 128 GB unified memory, Python 3.12.3. Peak RSS reported in MiB after correcting for macOS reporting bytes; p50 values measure process CPU time.
- **Environments:** Main env (`torch 2.16.0`, `transformers 5.27.1`, `agnost-pii 0.5.2`, `huggingface-hub 2.9.0`); GLiNER env (`torch 2.16.0`, `transformers 5.27.1`, `gliner 0.2.31`, `gliner2 2.2.2`, `protobuf 7.37.1` for SentencePiece conversion).
- **Threading & controls:** OpenMP threads pinned to each system's configured thread count; tokenizer parallelism disabled; each model ran in its own isolated process.
- **Scoring nuances:** `openai-privacy-filter` predicts **8 fixed categories** and does **not** cover `organisation` (`25.7%` of Panel B and `11.9%` of Panel D gold spans); the M3 Max harness also used the Transformers `token-classification` pipeline with `aggregation_strategy="simple"` rather than OpenAI's constrained Viterbi decoder (independent 32-benchmark evaluation, [`arXiv:2608.02616`](https://arxiv.org/abs/2608.02616), similarly reports OOD drops on narrative prose). `llmfusion-gliner-multi-pii-v1` evaluates its `urchade/gliner_multi_pii-v1` sidecar with 5 labels (not its GCC regex gateway). `nvidia-gliner-pii` and `llmfusion-gliner-multi-pii-v1` logged truncation at their 384-token limit while scored against full document annotations. `DataAnonymiser/DARE` was evaluated under optional non-commercial `CC BY-NC 4.0` terms.

---

## Phase 5.5: Real Zero-PII Prose, Fresh Panel H (`2,585` Docs), Rule Guards & Tuned Cascade

From `local/eval/phase55_results.json`, `local/eval/phase55_panel_h_comp.json`,
and `local/eval/phase55_rust_results.json`. Added two surgical `high_precision`
rule guards (IPv4 version-keyword prefix & software-license/`X.Y`-version guard on
bare `licen[sc]e` cues in both Python and Rust), **`5,067` screened real zero-PII
prose docs** ([`fetch_clean_prose.py`](../training/fetch_clean_prose.py): IETF RFCs,
`rust-lang/book`, `fastapi/fastapi`, `numpy/numpy`, Python 3.12 stdlib docs,
`cosmopedia-100k`), **`generate_hard_operational_negatives`** (no dates, times, or
IPv4s), real-clean-aware `cal` calibration (`clean_floor_cal`), and a brand-new
strictly disjoint **Panel H** (`panel_h_fresh_clean.jsonl`, `300` docs: `80`
disjoint RFCs + `75` `pallets/flask` + `75` `scikit-learn` + `70` hash-disjoint
Python 3.12 stdlib docs).

### 1. Phase 5.5 Python / ONNX Runtime (4 Standardized Models, `2,585` Docs)

`OOD4` = strictly out-of-distribution 4-panel macro mean across `B, D, E, F` (**excluding Panel A**). `mCln` = 3-panel macro clean unchanged rate across `C` (`200` tricky safe), `G` (`95` real everyday clean), and `H` (`300` unseen technical docs).

| Model (Former Name) | Role / Params / Disk | RSS (MB) | A Cov (p50) | B Cov | D Cov | E Cov | F Cov | C Cln (FP) | **G Cln (FP)** | **H Cln (FP)** | **mSpan** | **OOD4 (B/D/E/F)** | **mCrit** | **mCln (C/G/H)** |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| **`pro`** (`base-ettin-32m-v2-i8`) | **Max Recall** (`32.1M` / `102.2 MB`) | 372.6 | 0.970 (27.5 ms) | **0.911** | **0.967** | **0.989** | **0.998** | 0.995 (0.0000) | 0.768 (0.0125) | 0.967 (**0.0006**) | **0.9668** | **0.9661** | **0.9939** | 0.9100 |
| **`mini`** (`base-electra-v3-i8`) | **Tiny Footprint** (`13.5M` / `14.3 MB`) | **187.0** | 0.970 (20.0 ms) | 0.905 | 0.949 | 0.986 | 0.989 | **1.000 (0.0000)** | **0.821 (0.0092)** | **0.973** (0.0012) | 0.9596 | 0.9570 | 0.9781 | **0.9315** |
| **`base`** (`base-ettin-17m-v3-i8`) | **Default** (`16.9M` / `59.6 MB`) | 250.3 | **0.974 (12.6 ms)** | 0.874 | 0.963 | 0.986 | 0.991 | **1.000 (0.0000)** | 0.810 (0.0141) | 0.960 (0.0012) | 0.9576 | 0.9535 | **0.9938** | 0.9235 |
| **`nano`** (`nano-v4-i8`) | **Firehose** (`3.5M` / `4.2 MB`) | **93.6** | 0.954 (**4.7 ms**) | 0.835 | 0.844 | 0.942 | 0.963 | 0.745 | 0.621 (0.0239) | 0.883 (0.0049) | 0.9076 | 0.8962 | 0.9597 | 0.7498 |

### 2. Panel H Head-to-Head (`300` Unseen Real Technical Docs · All 19 Live Systems)

From `local/eval/phase55_results.json`, `local/eval/phase55_panel_h_comp.json`,
`local/eval/phase6_panel_h_extra.json`, and [`m3max_external_8panel.json`](m3max_external_8panel.json).

| System | Owner / Runtime | RSS (MB / MiB†) | H Clean Unchanged | H FP Char Rate | H p50 (ms) |
|---|---|---:|---:|---:|---:|
| `Agnost PII`† (`agnost-pii 0.5.2`, `75.4%` mSpan) | Agnost AI (PyTorch, 1t) | 738.7† | **1.000** | — | 6.5† |
| `OpenAI Privacy Filter`† (`76.1%` mSpan) | OpenAI (PyTorch, 4t) | 3,691.5† | 0.997 | — | 569.9† |
| **`Privacy Engine mini`** (`13.5M`, `14.3 MB`) | **Ours** (ONNX INT8, 1t) | 187.0 | **0.973** | 0.0012 | **7.2** |
| `OpenMed SuperClinical Base 184M` | OpenMed (PyTorch, 4t) | 961.4 | 0.970 | 0.0009 | 391.9 |
| **`Privacy Engine pro`** (`32.1M`, `102.2 MB`) | **Ours** (QAT sel. INT8, 1t) | 372.6 | 0.967 | **0.0006** | 9.8 |
| **`Privacy Engine base`** (`16.9M`, `59.6 MB`) | **Ours** (QAT sel. INT8, 1t) | 250.3 | 0.960 | 0.0012 | **5.1** |
| `Rizzo-PII 0.3B`† (Italian-first, `79.3%` mSpan) | Rizzo AI (PyTorch, 4t) | 1,500.9† | 0.960 | — | 46.8† |
| `Gravitee BERT-Small PII` | Gravitee.io (`28.7 MB` ONNX INT8) | 119.8 | 0.940 | 0.0015 | 14.3 |
| `Piiranha v1` (17-type schema, `58.7%` mSpan) | iii.org (PyTorch, 4t) | 1,127.0 | 0.940 | 0.0024 | 352.5 |
| `DataAnonymiser DARE`† (CC BY-NC 4.0, `98.3%` mSpan) | DataAnonymiser (PyTorch, 4t) | 1,738.8† | 0.920 | — | 51.2† |
| `OpenMed SuperClinical Small 44M` | OpenMed (PyTorch, 1t) | 804.0 | 0.900 | 0.0038 | 135.1 |
| **`Privacy Engine nano`** (`3.5M`, `4.2 MB`) | **Ours** (ONNX INT8, 1t) | **93.6** | 0.883 | 0.0049 | **1.8** |
| `Privacy Engine Rules` (`rules-llm`, zero-dep) | **Ours** (Pure Python, 1t) | **25.3** | 0.873 | 0.0178 | **0.6** |
| `OpenMed privacy-filter-nemotron-v2` (`4 thr`) | OpenMed (PyTorch, 4t) | 2,290.4 | 0.827 | 0.0073 | 698.0 |
| `NVIDIA GLiNER-PII`† (384-tok cap) | NVIDIA (GLiNER, 4t) | 4,762.3† | 0.797 | — | 428.7† |
| `Isotonic DistilBERT v2` (CC BY-NC 4.0) | Isotonic (PyTorch, 1t) | 603.4 | 0.667 | 0.0119 | 50.0 |
| `Fastino GLiNER2`† | Fastino (GLiNER2, 4t) | 4,448.7† | 0.647 | — | 155.8† |
| `LLMFusion GLiNER Sidecar`† (5-lbl, 384-tok) | LLM Fusion (GLiNER, 1t) | 3,559.1† | 0.573 | — | 77.5† |
| `Microsoft Presidio` (`en_core_web_lg`) | Microsoft (spaCy, 1t) | 1,048.4 | 0.470 | 0.0251 | 10.0 |

### 3. Phase 5.5 Rust CLI (`privacy-engine-rs`) & Tuned 3-Stage Cascade (`2,585` Docs)

Tuned cascade defaults: `--merge-mode replace`, `--conf-cut 0.78`, `--risk-cut 0.80`, `--cap-run 3`. Escalation dropped from **`91.35% → 58.87%`**, Panel A p50 dropped **`11.08 → 8.61 ms` (`base`) / `26.61 → 18.25 ms` (`pro`)**, and clean preservation surged **`+26 to +29 pts`**.

| System | RSS (MB) | A Cov / p50 / p95 | B Cov | D Cov | E Cov | F Cov | C Cln (p50) | G Cln (FP) | H Cln (FP) | **mSpan** | **OOD4 (B/D/E/F)** | **mCrit** | **mCln (C/G/H)** | 4c A (`docs/s`) | Esc |
|---|---:|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| **`rust-pro`** (`32.1M`) | 303.7 | 0.977 / 24.64 / 122.43 | 0.906 | **0.967** | **0.989** | **0.998** | 0.995 (6.663) | 0.768 (0.0125) | 0.967 (**0.0006**) | **0.9673** | **0.9649** | 0.9918 | 0.9100 | 108.3 | — |
| **`rust-mini`** (`13.5M`) | **131.9** | 0.977 / 16.19 / 81.29 | **0.911** | 0.949 | 0.986 | 0.986 | **1.000** (4.123) | **0.821 (0.0092)** | **0.973** (0.0012) | 0.9618 | 0.9579 | 0.9760 | **0.9315** | 147.2 | — |
| **`rust-base`** (`16.9M`) | 196.7 | **0.981** / **9.07** / 48.79 | 0.874 | 0.963 | 0.986 | 0.996 | **1.000** (3.112) | 0.810 (0.0141) | 0.960 (0.0012) | 0.9598 | 0.9544 | **0.9927** | 0.9235 | **278.7** | — |
| **`rust-nano`** (`3.5M`) | **99.6** | 0.961 / **2.16** / 7.42 | 0.830 | 0.844 | 0.942 | 0.962 | 0.745 (**0.723**) | 0.621 (0.0239) | 0.883 (0.0049) | 0.9078 | 0.8946 | 0.9620 | 0.7498 | **1,078.0** | — |
| `rust-cascade-base-replace` | 203.3 | 0.978 / **8.61** / 58.32 | 0.873 | 0.897 | 0.981 | 0.993 | 0.965 (3.868) | 0.747 (0.0148) | 0.947 (0.0024) | 0.9443 | 0.9360 | 0.9914 | 0.8864 | 246.5 | **0.5887** |
| `rust-cascade-base-union` | 203.3 | **0.982** / **7.58** / 47.45 | 0.903 | 0.899 | **0.989** | 0.995 | 0.745 (3.119) | 0.621 (0.0267) | 0.883 (0.0052) | 0.9534 | 0.9463 | **0.9945** | 0.7498 | 257.2 | **0.5887** |
| `rust-cascade-pro-replace` | 310.6 | 0.974 / 18.25 / 121.72 | 0.906 | 0.900 | 0.982 | 0.995 | 0.960 (6.834) | 0.726 (0.0131) | 0.950 (0.0018) | 0.9514 | 0.9458 | 0.9910 | 0.8788 | 112.2 | **0.5887** |

---

## Phase 5: 7-Panel Multi-Domain Benchmark (20 Python/ONNX/PT + 8 Rust CLI/Cascade Systems, `2,285` Docs)

From `local/eval/phase5_results.json` and `local/eval/phase5_rust_results.json`.
All 7 evaluation panels are strictly excluded from Phase 5 training splits via
exact SHA-256 **and** 64-hash LSH MinHash near-duplicate filtering (`threshold=0.75`,
deterministic `zlib.crc32` shingles).

### Phase 5 Held-Out Evaluation Panels (`2,285` Docs Total)

| Panel | File | Docs | Gold Spans | Role / Source |
|---|---|---:|---:|---|
| **A** (in-dist) | `panel_a_indist.jsonl` | 500 | 4,075 | OpenPII EN val + Nemotron-PII test |
| **B** (OOD finance) | `panel_b_gretel.jsonl` | 500 | 2,585 | `gretelai/synthetic_pii_finance_multilingual` (`English_test`) |
| **C** (synth clean) | `panel_c_clean.jsonl` | 200 | 0 | Disjoint zero-PII tricky capitalized prose |
| **D** (hard) | `panel_d_hard.jsonl` | 240 | 700 | `aitrainingdatabroker/pii-span-benchmark-hard` (subtle spans + hard negatives) |
| **E** (CEE UK/US) | `panel_e_cee.jsonl` | 400 | 623 | `flowxai/cee-pii-bench` v0.2 (English UK/US) |
| **F** (agentic OOD) | `panel_f_agent.jsonl` | 350 | 1,694 | `Tamarillo/agent-pii-secrets-2026` (Phi-4 OOD) + `weio-ops/pii-and-secret-redaction-eval-100` |
| **G** (real clean) | `panel_g_real_clean.jsonl` | 95 | 0 | Real benign prose (`pii-span-hard` negs + `weio` negs + 8 `ylemis` `en-IN` benign + 51 `privacy-engine` doc paragraphs) |

**Transparency notes:**
- `panel_d_hard.jsonl` and `panel_g_real_clean.jsonl` share **12** exact hard-negative docs (verified by SHA-256).
- **`gravitee-io/bert-small-pii-detection`**'s published training mix includes `gretelai/synthetic_pii_finance_multilingual` (Panel B's source — **25,948 rows**), which we explicitly excluded from our Phase 5 training splits.
- `cisco_0` was excluded from training because it omits `person`/`organisation` labels.
- `base-ettin-17m-v2` epochs 1–2 ran before replacing Python's salted `hash()` with `zlib.crc32` in MinHash `_shingles`; epoch 3 and export both used `PYTHONHASHSEED=0` (and `base-ettin-32m` / `base-electra-v2` used deterministic `crc32` with bit-identical splits across all epochs). All 7 holdout panels A–G were excluded on every run.
- `OpenMed-Large-434M` was evaluated via ONNX INT8 only (4 thr); `OpenMed-Small-44M` and `OpenMed-Base-184M` were evaluated in **both** ONNX INT8 and unquantized PyTorch FP32 so runtime speed and full accuracy are reported separately.

### 1. Live 20-System Python / ONNX Runtime / PyTorch Benchmark (`2,285` Docs)

**Plain-English guide to the metrics** (see [Choosing a Model](../docs/HOW_IT_WORKS.md#5-why-are-there-four-model-sizes) for which checkpoint to pick):
- **`Disk (MB)`:** Download size of the model files on disk.
- **`RSS (MB)`:** Peak memory (RAM) used to keep the engine running on one CPU process.
- **`p50` (ms):** Typical time to scan one average message or email (lower is faster).
- **`mSpan` (PII caught):** Equal-weight average across the 5 PII panels (`A, B, D, E, F`) of **released-document** span coverage (withheld docs excluded from the denominator so blocking everything cannot inflate recall).
- **`mCrit` (High-risk secrets caught):** Equal-weight average across the 5 PII panels of **all-document** coverage on critical categories (credit cards, passports, national/tax/employee IDs, bank accounts, passwords/credentials), where withheld docs count as non-exposed.
- **`C` / `G Cln` and `FP` (Normal text left alone):** On zero-PII documents (`C` tricky safe sentences, `G` real everyday prose), share of whole documents left completely untouched; `FP` is the share of innocent characters accidentally masked.

`mSpan` = 5-panel macro mean released span coverage across A, B, D, E, F; `mCrit` = macro critical-category all-doc coverage; `mCln (C/G)` = macro clean unchanged rate across C and G.

| System | Owner / Runtime | Disk (MB) | RSS (MB) | A Cov / Crit / p50 | B Cov / Crit / p50 | D Cov | E Cov | F Cov | C Cln / FP | G Cln / FP | **mSpan** | **mCrit** | **mCln (C/G)** |
|---|---|---:|---:|---|---|---:|---:|---:|---|---|---:|---:|---:|
| **`base-ettin-17m-v2-i8`** | **Ours** (QAT sel. INT8, 1t) | 59.6 | **250.1** | **0.975** / 0.990 / **12.5 ms** | 0.891 / 0.953 / **55.0 ms** | **0.971** | **0.997** | **0.994** | 0.985 / 0.0004 | 0.484 / 0.0338 | **0.9657** | 0.9877 | 0.7346 |
| **`base-ettin-32m-i8`** | **Ours** (QAT sel. INT8, 1t) | 102.2 | 372.4 | 0.969 / 0.991 / 26.9 ms | 0.901 / **0.958** / 132.4 ms | 0.967 | 0.994 | 0.993 | 0.985 / 0.0004 | 0.558 / 0.0268 | **0.9647** | **0.9888** | **0.7714** |
| **`base-electra-v2-i8`** | **Ours** (MM+G INT8, 1t) | **14.3** | **186.6** | 0.967 / 0.991 / 18.3 ms | **0.913** / 0.953 / 76.9 ms | 0.954 | 0.990 | 0.988 | 0.975 / 0.0004 | 0.558 / 0.0313 | **0.9625** | 0.9845 | 0.7664 |
| `base-ettin-32m-fp32` | **Ours** (FP32, 1t) | 128.5 | 446.3 | 0.969 / 0.993 / 38.5 ms | 0.884 / 0.948 / 167.1 ms | 0.950 | 0.995 | 0.992 | 0.990 / 0.0003 | 0.579 / 0.0287 | 0.9581 | 0.9879 | 0.7844 |
| `base-ettin-17m-v2-fp32` | **Ours** (FP32, 1t) | 67.7 | 271.5 | 0.969 / 0.990 / 15.1 ms | 0.854 / 0.938 / 68.7 ms | 0.951 | 0.990 | 0.990 | 0.990 / 0.0002 | 0.579 / 0.0283 | 0.9509 | 0.9854 | 0.7844 |
| `base-electra-i8` | **Ours** Ph.2 (INT8, 1t) | 15.0 | 186.9 | 0.978 / 0.995 / 19.9 ms | 0.875 / 0.953 / 82.7 ms | 0.943 | 0.981 | 0.974 | 0.995 / 0.0001 | 0.516 / 0.0396 | 0.9501 | 0.9821 | 0.7554 |
| `base-ettin-17m-fp32` | **Ours** Ph.3 (FP32, 1t) | 71.3 | 271.4 | 0.975 / 0.995 / 14.2 ms | 0.842 / 0.948 / 69.5 ms | 0.943 | 0.982 | 0.981 | **1.000** / 0.0000 | 0.600 / 0.0302 | 0.9444 | 0.9808 | **0.8000** |
| **`nano-v3-i8`** | **Ours** Ph.5 (INT8, 1t) | **4.2** | **93.1** | 0.961 / 0.990 / **4.3 ms** | 0.859 / 0.917 / **13.4 ms** | 0.863 | 0.958 | 0.976 | 0.705 / 0.0177 | 0.474 / 0.0496 | 0.9233 | 0.9622 | 0.5894 |
| `nano-v2-i8` | **Ours** Ph.2 (INT8, 1t) | 4.2 | 93.5 | 0.971 / 0.991 / 4.2 ms | 0.824 / 0.911 / 12.8 ms | 0.867 | 0.958 | 0.976 | 0.775 / 0.0116 | 0.410 / 0.0533 | 0.9192 | 0.9763 | 0.5927 |
| `rules-llm` | **Ours** (zero-dep, 1t) | 0.0 | **33.0** | 0.586 / 0.653 / **3.6 ms** | 0.594 / 0.823 / 10.2 ms | 0.579 | 0.701 | 0.726 | 0.910 / 0.0111 | 0.621 / 0.0468 | 0.6371 | 0.8117 | 0.7655 |
| `OpenMed SuperClinical Small 44M` | OpenMed (PyTorch, 1t) | — | 1121.5 | 0.963 / 0.995 / 184.3 ms | 0.810 / 0.932 / 547.9 ms | **0.994** | 0.994 | 0.966 | 0.310 / 0.0634 | 0.474 / 0.0482 | 0.9454 | 0.9701 | 0.3919 |
| `OpenMed SuperClinical Base 184M` | OpenMed (PyTorch, 4t) | — | 1310.2 | 0.950 / 0.986 / 527.2 ms | 0.778 / 0.786 / 1515.2 ms | 0.977 | 0.986 | 0.979 | 0.450 / 0.0390 | 0.621 / 0.0348 | 0.9339 | 0.9473 | 0.5355 |
| `OpenMed privacy-filter-nemotron-v2` | OpenMed (PyTorch, 4t) | — | 2840.3 | 0.963 / 0.995 / 1160.6 ms | 0.722 / 0.948 / 1884.6 ms | 0.904 | 0.974 | 0.962 | 0.860 / 0.0083 | 0.495 / 0.0407 | 0.9052 | 0.9714 | 0.6774 |
| `Isotonic distilbert_finetuned_ai4privacy_v2` | Isotonic (PyTorch, 1t) | — | 665.5 | 0.863 / 0.915 / 116.4 ms | 0.692 / 0.911 / 305.8 ms | 0.951 | 0.986 | 0.779 | 0.440 / 0.0281 | 0.242 / 0.0698 | 0.8541 | 0.9261 | 0.3411 |
| `OpenMed SuperClinical Small 44M` (ONNX INT8) | OpenMed (ONNX INT8, 1t) | 467.1 | 998.4 | 0.859 / 0.938 / 57.4 ms | 0.660 / 0.693 / 245.5 ms | 0.944 | 0.982 | 0.814 | 0.365 / 0.0492 | 0.547 / 0.0374 | 0.8519 | 0.8685 | 0.4562 |
| `Gravitee bert-small-pii-detection`\* | Gravitee.io (ONNX INT8, 1t) | 28.7 | 149.9 | 0.771 / 0.712 / 29.1 ms | **0.936**\* / 0.792 / 96.8 ms | 0.920 | 0.843 | 0.753 | 0.505 / 0.0453 | 0.768 / 0.0146 | 0.8446 | 0.8203 | 0.6367 |
| `Microsoft Presidio` (`en_core_web_lg`) | Microsoft (spaCy, 1t) | — | 1058.4 | 0.693 / 0.549 / 18.5 ms | 0.758 / 0.609 / 40.0 ms | 0.896 | 0.751 | 0.703 | 0.095 / 0.1033 | 0.253 / 0.0884 | 0.7601 | 0.7052 | 0.1738 |
| `OpenMed SuperClinical Base 184M` (ONNX INT8) | OpenMed (ONNX INT8, 1t) | 539.0 | 1069.2 | 0.639 / 0.588 / 120.1 ms | 0.427 / 0.286 / 479.2 ms | 0.673 | 0.753 | 0.490 | 0.795 / 0.0142 | 0.716 / 0.0281 | 0.5963 | 0.5798 | 0.7554 |
| `Piiranha v1` (4 thr) | iii.org (PyTorch, 4t) | — | 1645.7 | 0.555 / 0.669 / 562.2 ms | 0.409 / 0.391 / 1366.2 ms | 0.761 | 0.652 | 0.559 | 0.785 / 0.0143 | 0.747 / 0.0167 | 0.5872 | 0.4921 | 0.7662 |
| `OpenMed SuperClinical Large 434M` (ONNX INT8) | OpenMed (ONNX INT8, 4t) | 1035.3 | 2092.6 | 0.342 / 0.336 / 526.2 ms | 0.269 / 0.281 / 1696.1 ms | 0.219 | 0.509 | 0.368 | 1.000 / 0.0000 | 0.853 / 0.0188 | 0.3411 | 0.2797 | 0.9263 |

\*`gravitee-io/bert-small-pii-detection` includes Panel B's upstream `gretelai/synthetic_pii_finance_multilingual` corpus in its training mix; excluded from ours.

### 2. 5-Way Quantization Ablation on Multi-Domain `cal` (925 Docs)

| Model | FP32 Ref (`span` / `f1` / MB) | `static_qdq_p9999` | `static_qdq_selective` | `dynamic_selective` | `dynamic_matmul` | `dynamic_matmul_gather` | Selected (Gate) |
|---|---|---|---|---|---|---|---|
| `base-electra-v2` (13.5M) | `0.9277` / `0.9501` / 54.3 MB | `0.7048` / `0.9012` (26.3 MB) | `0.5455` / `0.8627` (38.0 MB) | `0.9254` / `0.9498` (37.9 MB) | `0.9244` / `0.9507` (26.2 MB) | **`0.9247` / `0.9497` (14.3 MB)** | `dynamic_matmul_gather` (PASS) |
| `base-ettin-17m-v2` (16.9M + QAT) | `0.9555` / `0.9433` / 67.7 MB | *(pre-fix shape err)* | *(pre-fix shape err)* | **`0.9511` / `0.9388` (59.6 MB)** | `0.8285` / `0.8921` (56.2 MB) | `0.8170` / `0.8896` (17.5 MB) | `dynamic_selective` (PASS) |
| `base-ettin-32m` (32.1M + QAT) | `0.9426` / `0.9351` / 128.5 MB | `0.5856` / `0.8511` (91.2 MB) | `0.9022` / `0.9313` (102.1 MB) | **`0.9395` / `0.9353` (102.2 MB)** | `0.8452` / `0.9127` (91.2 MB) | `0.8552` / `0.9142` (33.2 MB) | `dynamic_selective` (PASS) |

*Key finding:* Naive post-training dynamic INT8 breaks **both** ModernBERT (`-9.7` to `-13.9 pts`) and DeBERTa-v2 progressively with depth (`44M` 6L: `A 0.963 → 0.859`; `184M` 12L: `0.950 → 0.639`; `434M` 24L: `0.342` total collapse). Keeping `classifier`/head and `Wo`/output projections in FP32 (`dynamic_selective`) plus 1 lightweight STE fake-quant QAT epoch **solved ModernBERT INT8** — recovering `+31.7 pts` over full static QDQ and actually **improving** held-out OOD PII coverage over FP32 at lower latency and RAM.

### 3. Phase 5 Standalone Rust CLI (`privacy-engine-rs`) & 3-Stage Cascade (`2,285` Docs)

Zero-copy `TensorRef::from_array_view`, reusable input buffers, stripped `3.8 MB` binary (`release-cli`). 4-core throughput measured on Panel A (`500` docs, `--sessions 4 --batch-threads 4`).

| System | RSS (MB) | A Cov / p50 / p95 | B Cov / p50 | D Cov | E Cov | F Cov | C Cln / p50 | G Cln | **mSpan** | **mCrit** | **mCln (C/G)** | 4-Core A (`docs/s`) | Mean Esc |
|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `rust-rules-hp` | 61.5 | 0.205 / **0.14 ms** / 0.78 ms | 0.130 / **0.18 ms** | 0.396 | 0.345 | 0.477 | **1.000** / **0.009 ms** | **0.968** | 0.3106 | 0.6364 | **0.9842** | — | — |
| `rust-rules-full` | 67.2 | 0.320 / **0.17 ms** / 0.91 ms | 0.344 / **0.32 ms** | 0.411 | 0.493 | 0.517 | **1.000** / **0.010 ms** | **0.958** | 0.4169 | 0.6409 | **0.9789** | — | — |
| **`rust-nano-v3-i8`** | **99.9** | 0.968 / **2.01 ms** / 7.01 ms | 0.854 / **7.54 ms** | 0.863 | 0.958 | 0.975 | 0.705 / 0.565 ms | 0.474 | 0.9235 | 0.9611 | 0.5894 | **1,208.0** | — |
| **`rust-base-electra-v2-i8`** | **132.2** | 0.974 / 16.92 ms / 80.01 ms | **0.912** / 78.60 ms | 0.954 | 0.990 | 0.989 | 0.975 / 4.934 ms | **0.558** | 0.9639 | 0.9849 | 0.7664 | 142.6 | — |
| **`rust-base-ettin-17m-v2-i8`** | **196.8** | **0.983** / **9.31 ms** / 43.34 ms | 0.889 / 50.51 ms | **0.971** | **0.997** | **0.996** | **0.985** / 3.124 ms | 0.484 | **0.9672** | 0.9877 | 0.7346 | **254.6** | — |
| **`rust-base-ettin-32m-i8`** | 304.1 | 0.976 / 20.97 ms / 98.97 ms | 0.899 / 106.94 ms | 0.967 | 0.994 | 0.992 | **0.985** / 7.346 ms | **0.558** | 0.9654 | **0.9920** | **0.7714** | 95.3 | — |
| `rust-cascade-17m` (`0.78`/`0.40`) | 203.3 | **0.989** / 11.08 ms / 57.02 ms | 0.928 / 57.31 ms | 0.964 | 0.992 | **1.000** | 0.695 / 3.223 ms | 0.453 | **0.9746** | **0.9972** | 0.5738 | 194.9 | 0.9135 |
| `rust-cascade-32m` (`0.78`/`0.40`) | 310.6 | 0.983 / 26.61 ms / 132.65 ms | **0.930** / 115.75 ms | 0.967 | 0.992 | **1.000** | 0.700 / 6.594 ms | 0.453 | **0.9744** | **0.9962** | 0.5763 | 94.5 | 0.9135 |

*Cascade finding:* Unioning `nano-v3-i8` + `base-ettin-17m-v2-i8` achieved the **highest recall of all 28 evaluated configurations** (`mSpan=0.9746`, `mCrit=0.9972`, `F=1.000`), but `risk_cut=0.40` (below `nano-v3`'s calibrated `0.78`) escalated **`91.35%`** of docs on average (`100%` on A/B, `55.8%` on G) and inherited Nano's lower clean rate (`C=0.695`). Tuning escalation cuts upward and replacing rather than unioning findings on escalation is the clear next step for lower escalation and higher clean preservation.

### Honest State-of-the-Art Verdict (All 19 Live Systems)

- **Leads our 8-panel English CPU benchmark (and strictly OOD Panels `B, D, E, F` + `H`) among commercially licensed systems:** **Yes.** Across the full 8-panel suite (`2,585` docs, `9,677` gold spans), our 14–102 MB Apache-2.0/MIT models (`pro` `32.1M`, `mini` `13.5M`, `base` `16.9M`) occupy **#1, #2, and #3** among all commercially licensed systems in 5-panel macro PII span coverage (`96.0–96.7%` Rust / `95.8–96.7%` Python), strictly OOD 4-panel coverage excluding Panel A (`95.4–96.5%` Rust / `95.3–96.6%` Python), and high-risk critical coverage (`97.6–99.3%` Rust / `97.8–99.4%` Python), beating **OpenAI Privacy Filter** (`76.1%` mSpan — note 8-category no-`organisation` schema and `simple` aggregation†, `3.6 GiB`†), **NVIDIA GLiNER-PII** (`88.4%` mSpan, `4.7 GiB`†, `4.0%/47.4%` C/G clean), **Fastino GLiNER2** (`75.1%` mSpan, `4.3 GiB`†), **Rizzo-PII 0.3B** (`79.3%` mSpan, Italian-first), **Agnost PII** (`75.4%` mSpan, `92.0%` mCrit), and **OpenMed 44M / 184M / Nemotron-v2** (`90.5–94.5%` mSpan, `89.1–94.1%` OOD4, `0.8–2.8 GB` RAM) while running in **`9–25 ms`** (`132–304 MB` Rust RSS). *(Pending independent reproduction on external suites such as TAB, RedactionBench, and PII-Masking-300k.)*
- **Not a blanket universal SOTA claim — two real trade-offs & panel leaders:**
  1. **`DataAnonymiser/DARE` (`CC BY-NC 4.0`, gated)†** achieves higher raw recall (`98.3%` mSpan, `99.6%` mCrit vs `pro`'s `96.7%` / `99.4%`), but cannot be used commercially under CC BY-NC 4.0, consumes **`1,738.8 MiB`** RAM (`5.7×` `rust-pro`), and over-masks clean prose on Panels C/G (`47.5% / 44.2%` vs `99.5% / 76.8%`).
  2. **`Agnost PII` (`MIT`, `agnost-pii 0.5.2`)†** achieves the best clean preservation across all 3 clean panels (`100.0% / 91.6% / 100.0%` C/G/H vs `mini`'s `100.0% / 82.1% / 97.3%`), but catches **`20.6–21.3 pts` less PII** (`75.4%`) and **`7.3 pts` fewer high-risk secrets** (`92.0%`) at `2.4–5.6×` the RAM (`738.7 MiB`).
  3. **Targeted panel edges:** `openmed-small-44m-pt` edged Panel D (`0.994` vs `0.971` earlier Phase 5 / `0.967` `pro`), `gravitee-bert-small-i8` scored higher on Panel B (`0.936` vs `0.911`, though Panel B's upstream corpus is in Gravitee's training mix), and real-world everyday prose preservation (`G=76.8–82.1%` in Phase 5.5) still has room to improve. None of these measurements imply regulatory certification, multilingual accuracy, or a formal privacy guarantee.

---

## Historical Baseline: Phases 1–4 (3 Panels, `1,200` Docs)

## Environment & Methodology

- **Hardware:** `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz`, 4 vCPUs, 15 GiB RAM (AVX-512, no GPU)
- **Software stack:** Python `3.12.16`, `onnxruntime 1.32.0`, `tokenizers 0.23.3` (Python) / `0.22.2` (Rust), `numpy 2.4.6`, `rustc 1.100.0`, `ort 2.0.0-rc.15` (`load-dynamic`), `torch 2.16.0+cpu` (training and HF competitor baselines only; zero PyTorch for native ONNX inference), `transformers 5.27.1`, `presidio-analyzer 2.2.366`, `spacy 3.8.21` (`en_core_web_sm` / `en_core_web_lg 3.8.0`)
- **Inference threading:** 1 CPU thread per engine (`intra_op_num_threads=1`, `inter_op_num_threads=1`, spinning off) except `piiranha-v1 (4 thr)` which ran with 4 PyTorch threads because 1-thread latency exceeded `1 s/doc` on prose
- **Policy preset (`privacy-engine`):** `Policy.preset("llm")` (`regions=()`, `conflict_policy="most_specific"`, `rule_mode="auto"`)
- **Metrics:** Span-absence coverage on released docs (and all docs where withheld docs count as non-exposed), 95% Wilson CI, critical-category coverage (`national_id`, `passport`, `tax_id`, `employee_id`, `bank_account`, `credit_card`, `credential`), person coverage, withhold rate, Panel C clean unchanged rate, and `fp_char_rate` (masked non-gold chars / total non-gold chars).

### Held-Out Panels & Training Sources

| Role | Source | License (declared) | Size / Revision |
|---|---|---|---|
| Train / dev / cal | `ai4privacy/pii-masking-openpii-1.5m` (EN train) | CC BY 4.0 | `a785eb528e28be2693c3718a27e066970de5dadb` (`163,740` rows) |
| Train / dev / cal | `nvidia/Nemotron-PII` (train) | CC BY 4.0 | `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed` (`100,000` rows) |
| Clean negatives (train/dev/cal) | Synthetic zero-PII generator (`training/data.py`) | Apache-2.0 | 24 templates, 166 phrases (0 overlap vs Panel C) |
| **Panel A** (in-dist held-out) | 250 OpenPII val + 250 Nemotron test | CC BY 4.0 | `500` docs, `4,075` spans (`577` critical, `951` person) |
| **Panel B** (OOD finance prose) | `gretelai/synthetic_pii_finance_multilingual` (`English_test`) | Apache-2.0 / upstream | `7b844d16738527a04264f50214cb426a4cea0897` (`500` docs, `2,585` spans, `192` critical, `797` person) |
| **Panel C** (clean zero-PII) | Disjoint zero-PII prose (`eval_suite.py`) | Apache-2.0 | `200` docs, `0` gold spans (tricky capitalized product/status phrases) |

All `1,200` SHA-256 text digests from Panels A, B, and C were excluded before
sampling `train`, `dev`, and `cal`.

---

## Live Wide-Product Benchmark (11 Systems, 1,200 Held-Out Docs)

From `local/eval/phase3_results.json` (Python runtime, isolated subprocesses,
pure ONNX Runtime for `privacy-engine` neural models, PyTorch CPU for HF
competitors, spaCy for Presidio). Disk sizes count inference artifacts only
(`detector.onnx`, `model.json`, and `tokenizer.json` for transformers).

| System | Owner / License | Disk (MB) | Peak RSS (MB) | Load (ms) | Panel A Cov [95% CI] | A Crit | A Person | A Hold | A p50 / p95 (ms) | Panel B Cov [95% CI] | B Crit | B Hold | B p50 (ms) | C Clean | C FP char |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---:|
| `rules-llm` | **Ours** (Apache-2.0) | 0.00 | 32.1 | 2.0 | 0.586 [0.570, 0.602] | 0.653 | 0.502 | 0.082 | 3.89 / 9.85 | 0.593 [0.573, 0.613] | 0.818 | 0.122 | 10.48 | 0.910 | 0.0111 |
| `legacy-3.46m-hp` | **Ours** old `large` (FP32) | 13.86 | 108.3 | 539.8 | 0.969 [0.963, 0.974] | 0.995 | 0.985 | 0.016 | 5.72 / 15.74 | 0.923 [0.912, 0.932] | 0.995 | 0.008 | 16.51 | 0.255 | 0.0620 |
| **`nano-v2-i8`** | **Ours** `large_v2` (Apache-2.0 code) | **4.24** | **90.5** | **456.1** | **0.971** [0.966, 0.976] | 0.993 | 0.990 | 0.018 | **5.49 / 14.74** | 0.824 [0.809, 0.839] | 0.912 | 0.020 | **16.37** | 0.775 | 0.0116 |
| **`base-electra-i8`** | **Ours** `electra-small` (Apache-2.0) | **14.95** | **185.2** | **640.1** | **0.976** [0.971, 0.981] | **0.995** | **0.997** | 0.022 | **20.76 / 87.35** | **0.875** [0.861, 0.887] | **0.953** | 0.034 | **82.33** | **0.995** | **0.0001** |
| **`base-ettin-17m-fp32`** | **Ours** `ettin-encoder-17m` (MIT) | 71.28 | 270.5 | 825.7 | **0.976** [0.970, 0.980] | **0.995** | 0.994 | **0.016** | **15.35 / 66.95** | 0.842 [0.827, 0.856] | 0.948 | 0.034 | **65.83** | **1.000** | **0.0000** |
| `base-ettin-17m-i8` | **Ours** dynamic INT8 (MIT) | 20.83 | 152.4 | 717.7 | 0.948 [0.941, 0.954] | 0.986 | 0.982 | 0.020 | 10.96 / 48.50 | 0.799 [0.783, 0.815] | 0.917 | 0.060 | 49.06 | 0.985 | 0.0006 |
| `presidio-sm` | Competitor (MIT, `en_core_web_sm`) | N/A | 462.9 | 5610.8 | 0.695 [0.680, 0.709] | 0.593 | 0.697 | 0.000 | 17.48 / 37.26 | 0.732 [0.715, 0.749] | 0.615 | 0.000 | 37.61 | 0.105 | 0.1278 |
| `presidio-lg` | Competitor (MIT, `en_core_web_lg`) | N/A | 1056.8 | 9421.0 | 0.693 [0.678, 0.707] | 0.549 | 0.768 | 0.000 | 17.97 / 38.37 | 0.758 [0.741, 0.774] | 0.609 | 0.000 | 39.40 | 0.095 | 0.1033 |
| `openmed-small-44m` | Competitor (Apache-2.0, HF) | N/A | 1120.0 | 4542.6 | 0.963 [0.956, 0.968] | 0.995 | 0.930 | 0.000 | 189.03 / 422.06 | 0.810 [0.795, 0.825] | 0.932 | 0.000 | 535.84 | 0.310 | 0.0634 |
| `isotonic-distilbert` | Competitor (CC BY-NC 4.0, HF) | N/A | 663.6 | 4111.9 | 0.863 [0.852, 0.874] | 0.915 | 0.841 | 0.000 | 112.98 / 262.67 | 0.692 [0.674, 0.709] | 0.912 | 0.000 | 294.60 | 0.440 | 0.0281 |
| `piiranha-v1 (4 thr)` | Competitor (CC BY-NC-ND 4.0, HF, 17 types) | N/A | 1640.2 | 5742.6 | 0.555 [0.540, 0.570] | 0.669 | 0.738 | 0.000 | 552.80 / 1083.20 | 0.409 [0.390, 0.428] | 0.391 | 0.000 | 1333.45 | 0.785 | 0.0143 |

Competitor Hugging Face IDs evaluated via `eval_suite.py` (`kind="hf_ner"`):
- `openmed-small-44m`: `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` (Apache-2.0)
- `isotonic-distilbert`: `Isotonic/distilbert_finetuned_ai4privacy_v2` (CC BY-NC 4.0)
- `piiranha-v1 (4 thr)`: `iiiorg/piiranha-v1-detect-personal-information` (CC BY-NC-ND 4.0, 17-type schema — narrower than our 36-category panel)

Key positioning takeaways:
- **`base-electra-i8` (Ours, `14.95 MB`)** is the best compact default: beats `openmed-small-44m` in coverage on Panel A (`0.976` vs `0.963`), Panel B (`0.875` vs `0.810`), and Panel C (`0.995` vs `0.310`) while running **9.1× faster** on Panel A (`20.8 ms` vs `189.0 ms`) and using **6.0× less RAM** (`185 MB` vs `1,120 MB`).
- **`base-ettin-17m-fp32` (Ours, `71.28 MB`)** is the fastest transformer (**`15.35 ms`** Panel A, **`65.83 ms`** Panel B) and the only system hitting **`1.000` clean unchanged (`200/200`, `0.0000` FP char rate)** on Panel C.
- **Why `base-ettin-17m-i8` regressed:** naive post-training dynamic INT8 dropped `base-ettin-17m` `cal` span coverage from `0.974` → `0.867` (`MatMul`-only) / `0.858` (`MatMul+Gather`) and Panel A `0.976` → `0.948` due to ModernBERT GeGLU/RoPE activation outliers (`cal` FP32 `char_f1=0.955` vs `i8` `0.930–0.932`, parity max diff `1.91e-5`). Ship `base-ettin-17m-fp32` rather than naive dynamic INT8 until QAT or static per-channel calibration is added.
- **`nano-v2-i8` (Ours, `4.24 MB`)** delivers the lowest neural RAM (`90.5 MB` Python, `97.5 MB` Rust CLI) and ultra-low latency (`5.49 ms` Python, `4.62 ms` PyO3, `2.51 ms` Rust CLI) with `0.971` Panel A coverage and `0.775` Panel C clean preservation.
- **Caveat on competitor comparison:** HF competitors ran through PyTorch CPU (`transformers`) rather than custom INT8 ONNX exports, which accounts for part of their memory and latency overhead; accuracy metrics (Panels A/B/C) are independent of runtime.

---

## Prior Research Archive Context (Separate 500-Doc Control Split)

The table below comes from earlier internal control runs
(`control-*-test.json`, archived separately from this public package).
It evaluated a **different 500-doc split** (`n=500`, `3,538` gold spans, `496`
critical, only `8` clean docs), so **do not mix these rows directly** with the
2,585-doc live 8-panel A–H tables above. It is included solely for historical
transparency on larger models (**OpenAI Privacy Filter**, **Fastino GLiNER2**,
**OpenMed Nemotron-v2 BIOES**, **Gravitee BERT-Small**, and **Microsoft Presidio**):

| System (Exact Repo / Revision) | Owner / License | Peak RSS (MB) | Load (ms) | Span Cov | Crit Cov | Whole Clean | Char F1 | Unmarked Kept | p50 / p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| [`microsoft/presidio`](https://github.com/microsoft/presidio) (`presidio-analyzer 2.2.366`) | Microsoft · MIT | 509.0 | 7362.9 | 0.583 | 0.458 | 0.073 | 0.272 | 0.949 | 20.1 / 30.4 |
| [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter) (raw Q4 ONNX, `7ffa9a04`) | OpenAI · Apache-2.0 | 1051.6 | 3796.6 | 0.735 | 0.881 | 0.266 | 0.333 | 0.992 | 357.6 / 482.5 |
| [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter) (Q4 ONNX BIOES, `7ffa9a04`) | OpenAI · Apache-2.0 | 1055.6 | 3040.0 | 0.739 | 0.901 | 0.285 | 0.339 | 0.992 | 341.3 / 466.6 |
| [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter) (native PyTorch, `7ffa9a04`) | OpenAI · Apache-2.0 | 3435.7 | 9023.8 | 0.741 | 0.899 | 0.270 | 0.334 | 0.992 | 488.4 / 649.6 |
| [`gravitee-io/bert-small-pii-detection`](https://huggingface.co/gravitee-io/bert-small-pii-detection) | Gravitee.io · Apache-2.0 | 134.8 | 266.3 | 0.758 | 0.708 | 0.244 | 0.477 | 0.984 | 27.8 / 39.9 |
| [`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) | Fastino · Apache-2.0 | 3093.7 | 15104.5 | 0.762 | 0.901 | 0.232 | 0.493 | 0.990 | 1189.0 / 1487.5 |
| [`OpenMed/privacy-filter-nemotron-v2`](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) (BIOES) | OpenMed · Apache-2.0 | 2892.3 | 8168.7 | 0.955 | 0.996 | 0.758 | 0.893 | 0.996 | 329.4 / 457.0 |
| `candidate-independent` (legacy 3.46M independent) | **Ours** (old) | **73.3** | — | 0.948 | 0.992 | 0.728 | 0.586 | 0.925 | **2.5** / — |
| `candidate-neural` (legacy 3.46M neural-only) | **Ours** (old) | 93.3 | 120.3 | 0.937 | 0.988 | 0.661 | 0.780 | 0.988 | 3.0 / 4.1 |
| `candidate` (legacy 3.46M + old full rules) | **Ours** (old) | 93.3 | 158.1 | **0.958** | **1.000** | **0.774** | 0.611 | 0.930 | 3.8 / 5.1 |

---

## Broader Landscape & Executed External 8-Panel Competitors

All 7 external systems pinned in [`pending_competitors.json`](pending_competitors.json)
(wired into [`eval_suite.py`](eval_suite.py)) were **executed in full on all 8
frozen panels (`2,585` docs, `9,677` gold spans) on Apple M3 Max CPU** and saved
in [`m3max_external_8panel.json`](m3max_external_8panel.json) (summary table in
[Live External 8-Panel Run above](#live-external-8-panel-run-7-systems--apple-m3-max-cpu--2585-docs)). The table
below keeps their exact pinned commit SHAs, licenses, and adapter kinds for
reproduction:

| System | Exact Repo / Pinned SHA | Owner / License | Architecture, Size & Focus | `eval_suite.py` Kind |
|---|---|---|---|---|
| OpenAI Privacy Filter | [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter) (`7ffa9a043d54d1be65afb281eddf0ffbe629385b`) | OpenAI · Apache-2.0 | 1.5B total / 50M active sparse-MoE (`2.8 GB` safetensors), 8 categories | `openai_privacy_filter` |
| NVIDIA GLiNER-PII | [`nvidia/gliner-PII`](https://huggingface.co/nvidia/gliner-PII) (`bd23e8ef4425fd04e34c5204ab49ffaa706eae79`) | NVIDIA · NVIDIA Open Model | GLiNER-large (`1.78 GB`), 55+ PII/PHI categories, EN | `gliner` |
| Fastino GLiNER2 | [`fastino/gliner2-privacy-filter-PII-multi`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi) (`bb79244e189b0b5ae62b0abe00922b5931800864`) | Fastino · Apache-2.0 | GLiNER2 extractor (`1.23 GB`), EN/FR | `gliner2` |
| Agnost PII | [`AgnostAI/agnost-pii`](https://huggingface.co/AgnostAI/agnost-pii) (`e1f7b4f19a7ec471eece7e4f9a8f332c6d31e1db`) | Agnost AI · MIT | 32M `ettin-encoder-32m` (`128 MB` safetensors / `53.5 MB` mixed INT8 ONNX), agent/OTel traces | `agnost_pii` *(or `hf_ner`)* |
| Rizzo-PII `0.3B` | [`Rizzo-AI-Academy/rizzo-pii`](https://github.com/Rizzo-AI-Academy/rizzo-pii) / [`rizzoaiacademy/rizzo-pii-0.3B`](https://huggingface.co/rizzoaiacademy/rizzo-pii-0.3B) (`c21b36ac2784f837737a408be9f5273ea48847e4`) | Rizzo AI · MIT | ~308M `mmBERT-base` (`1.23 GB`), 22 categories, **Italian-first legal** | `hf_ner` |
| DARE | [`DataAnonymiser/DARE`](https://huggingface.co/DataAnonymiser/DARE) (`09039ccd3602713e52c6b550cf5e59967b1ba7cf`) | DataAnonymiser · CC BY-NC 4.0 *(gated)* | 308M `mmBERT-base` (`1.23 GB`), 58 types, 13 languages, `tau=0.175` | `dare` |
| LLMFusion Enterprise AI Harness | [`moez89/llmfusion-enterprise-ai-harness`](https://github.com/moez89/llmfusion-enterprise-ai-harness) (`urchade/gliner_multi_pii-v1@1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d`) | LLM Fusion · Apache-2.0 | GCC regex/checksum gateway (`gateway/detector.py`) + GLiNER multi-PII sidecar (`ner_service/`, `1.16 GB`) | `gliner` *(sidecar model)* |

**Reproduce all 7 on a CPU host with Panels A–H downloaded:**

```sh
# Install optional competitor runtimes:
pip install torch transformers gliner gliner2 agnost-pii

# Run isolated subprocess benchmark across Panels A-H (2,585 docs):
PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 \
  python3 -B benchmarks/eval_suite.py \
  --specs benchmarks/pending_competitors.json \
  --panel-dir /path/to/panels \
  --out /tmp/external_competitors_results.json
```

---

## Phase 4: Rust Core, Criterion Wins, PyO3 A/B & Standalone CLI

Built with `rustc 1.100.0`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`
+ `strip = true` (CLI), and `RUSTFLAGS="-C target-cpu=native"`. Stripped
`privacy-engine-rs` binary size: **`3.88 MB`** (links `libonnxruntime.so.1.32.0`
dynamically via `ORT_DYLIB_PATH`).

### 1. Criterion Microbenchmarks (`privacy-engine-core`)

| Benchmark | Before / Baseline | After / Optimized | Ratio |
|---|---:|---:|---|
| `normalize` (`SAMPLE_UNICODE` NFKC vs ASCII fast-path) | `3.79 µs` | `120.14 ns` | **31.6× faster** |
| `rules_hp` PII (`RegexSet` vs direct SIMD `Regex`) | `215.94 µs` | `8.04 µs` | **26.9× faster** |
| `rules_hp` clean (`RegexSet` vs direct SIMD `Regex`) | `91.31 µs` | `4.22 µs` | **21.6× faster** |
| `features_encode` (fresh alloc vs reused `FeatureScratch`) | `5.98 µs` | `5.15 µs` | **1.16× faster** |
| `decode_interpret_64_tokens` (`onnx-17`, 69 heads) | — | `29.06 µs` | 24-byte `CompactFinding` |
| `decode_bio_64_tokens_71_labels` (BIO-71) | — | `19.50 µs` | 24-byte `CompactFinding` |

### 2. Pure Python vs Python + PyO3 (Zero-Boxing Bytes) vs Standalone Rust CLI

`local/eval/phase4_pyo3_off.json`, `local/eval/phase4_pyo3_on.json`, and
`local/eval/phase4_rust_cli_results.json`. All 1-session runs use `threads=1`.
4-core throughput runs on Panel A (`500` docs) using `rayon` + 4 lock-free
ONNX Runtime sessions (`--sessions 4 --batch-threads 4`).

| System | Runtime | Peak RSS (MB) | A Cov | A Crit | A Hold | A p50 / p95 (ms) | B Cov | B p50 (ms) | C Clean | C p50 (ms) | 4-Core A (`docs/s`) |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `rust-cli-rules`\* | **Rust CLI** (`3.88 MB`) | 60.4 | 0.206 | 0.475 | 0.014 | **0.116 / 0.676** | 0.130 | **0.188** | **1.000** | **0.008** | **14,112.3** |
| `nano-v2-i8` | Pure Python (`NO_RUST=1`) | 90.4 | 0.973 | 0.993 | 0.018 | 6.01 / 16.75 | 0.824 | 18.57 | 0.775 | 1.83 | — |
| `nano-v2-i8` | Python + PyO3 bytes | 91.4 | 0.972 | 0.993 | 0.018 | **4.62 / 12.96** | 0.824 | **13.21** | 0.775 | **1.12** | — |
| `nano-v2-i8` | **Rust CLI** (`3.88 MB`) | 97.5 | **0.980** | 0.993 | **0.014** | **2.51 / 8.95** | 0.824 | **8.80** | 0.775 | **0.79** | **1,187.6** |
| `base-electra-i8` | Pure Python (`NO_RUST=1`) | 184.2 | 0.978 | 0.995 | 0.022 | 20.74 / 89.77 | 0.875 | 82.38 | 0.995 | 5.36 | — |
| `base-electra-i8` | Python + PyO3 bytes | 185.1 | 0.979 | 0.995 | 0.022 | 19.93 / 86.70 | 0.875 | 82.58 | 0.995 | 4.84 | — |
| `base-electra-i8` | **Rust CLI** (`3.88 MB`) | **131.5** | **0.985** | 0.995 | **0.020** | **16.77 / 82.13** | 0.872 | 81.63 | 0.995 | **4.78** | **140.9** |
| `base-ettin-17m-fp32` | Pure Python (`NO_RUST=1`) | 270.6 | 0.975 | 0.995 | 0.016 | 16.40 / 69.02 | 0.842 | 69.71 | 1.000 | 4.12 | — |
| `base-ettin-17m-fp32` | Python + PyO3 bytes | 270.5 | 0.976 | 0.995 | 0.016 | 15.61 / 66.64 | 0.842 | 70.22 | 1.000 | 4.35 | — |
| `base-ettin-17m-fp32` | **Rust CLI** (`3.88 MB`) | **211.2** | **0.982** | 0.995 | **0.014** | **13.86 / 61.04** | 0.838 | **64.87** | **1.000** | 4.28 | **205.8** |

\*`rust-cli-rules` runs the linear-time `high_precision` DFA subset (not
Python's `rule_mode="full"` prose heuristics), intended as a fast pre-filter or
when paired with an ONNX detector.

**Parity verification (Rust CLI vs Python+PyO3):**
- `nano-v2-i8`: Panel A `cov diff=0.0079`, `crit diff=0.0000`; Panel B `cov diff=0.0004`, `crit diff=0.0105`; Panel C `clean diff=0.0000`.
- `base-electra-i8`: Panel A `cov diff=0.0064`, `crit diff=0.0000`; Panel B `cov diff=0.0027`, `crit diff=0.0052`; Panel C `clean diff=0.0000`.
- `base-ettin-17m-fp32`: Panel A `cov diff=0.0065`, `crit diff=0.0000`; Panel B `cov diff=0.0039`, `crit diff=0.0156`; Panel C `clean diff=0.0000`.
- `tests/test_rust_parity.py`: bit-exact `source-token-v1` feature parity (`diff=0`) across 100 Panel A docs plus synthetic Unicode docs, and exact decoder parity for both list and byte-buffer PyO3 paths.

**Speedups summarized:**
- `nano-v2-i8` end-to-end Rust CLI vs pure Python: **2.39× faster** on Panel A (`6.01` → `2.51 ms`), **2.11× faster** on Panel B (`18.57` → `8.80 ms`), **2.32× faster** on Panel C (`1.83` → `0.79 ms`), and **`1,187.6 docs/sec`** on 4 cores (`3.90×` scaling from `304.9 docs/sec` at 1 core).
- `base-electra-i8` Rust CLI vs pure Python: **19% lower** Panel A p50, **29% lower** Peak RSS (`184.2` → `131.5 MB`), **`140.9 docs/sec`** on 4 cores (`3.69×` scaling).
- `base-ettin-17m-fp32` Rust CLI vs pure Python: **16% lower** Panel A p50, **22% lower** Peak RSS (`270.6` → `211.2 MB`), **`205.8 docs/sec`** on 4 cores (`3.92×` scaling).

---

## Phase 1 Engineering Impact (Egress Hold & Latency Fixes)

Before fixing Pass-2 egress holds and rule/neural synergy, `legacy-3.46m-i8-hp`
withheld `45.4%` of Panel A, `91.6%` of Panel B, and `13.5%` of Panel C. Four
targeted fixes in `recognise.py` and `engine.py` eliminated nearly all false
holds while preserving cross-field echo checks:
1. **`Policy.rule_mode="auto"`** activates `high_precision` rules whenever a neural detector is attached.
2. **Possessive cue suffixes (`?+`), `_ID` stop-words, digit-required `postal_code`, `miss` in `_NOT_NAME`, delimiter-required bare `secret`.**
3. **Word-boundary `_contains()` + intra-field literal propagation.**
4. **Deterministic-only Pass 2 (`include_neural=False`).**

Measured before → after (`legacy-3.46m-hp`): Panel A hold `0.464 → 0.016`,
Panel B hold `0.906 → 0.008`, Panel C hold `0.130 → 0.000`; `rules-llm` Panel A
hold `0.280 → 0.082`, Panel B hold `0.444 → 0.122`.

---

## Training & Export Verification Summary

| Model | Base / Architecture | Data | Epochs | Cal Split (FP32) | PyTorch vs ONNX Diff | INT8 Status |
|---|---|---|---:|---|---:|---|
| `nano-v2` | `large_v2` (3.46M dilated `(1,2,4,1)`) | 12K OpenPII + 12K Nem + 6K clean (`30K`) | 6 | `span=0.969`, `crit=0.995`, `clean=0.991`, `char_f1=0.983` | `5.72e-6` | Lossless (`MatMul+Gather`, `4.24 MB`) |
| `base-electra` | `google/electra-small-discriminator` (13.5M, Apache-2.0) | 5K OpenPII + 5K Nem + 2K clean (`12K`) | 3 (`--freeze-layers 4`) | `span=0.976`, `crit=0.996`, `clean=1.000`, `char_f1=0.982` | `1.19e-5` | Lossless (`MatMul+Gather`, `14.95 MB`) |
| `base-ettin-17m` | `jhu-clsp/ettin-encoder-17m` (`refs/pr/5`, 16.9M cased ModernBERT, MIT) | 4K OpenPII + 8.5K Nem + 2.5K clean (`15K`, `org_boost=1.35`) | 3 (`--freeze-layers 1`) | `span=0.974`, `crit=0.986`, `clean=1.000`, `char_f1=0.955` | `1.91e-5` | Dynamic INT8 regressed (`char_f1=0.930–0.932`); use FP32 (`71.28 MB`) |

*(Note: `ModernBertForTokenClassification` drops MLM `decoder.weight`, leaving `tok_embeddings` random; `train_transformer.py` explicitly copies tied `tok_embeddings.weight` from `AutoModelForMaskedLM` and verifies `std > 0.03`.)*

## Honest Error Analysis & Limitations

1. **Panel B OOD `organisation` misses remain the #1 recall gap:** `base-electra` missed `223` orgs, `30` persons, `16` times, `12` addresses, `5` credit cards, `5` dates, `3` credentials; `nano-v2` missed `331` orgs, `49` persons, `21` addresses.
2. **Global English only by default:** `regions=()` handles general formats; regional checksum validation (`us`, `uk`, `eu`, `sg`) is opt-in. Non-English scripts, images/PDFs/OCR, and handwritten/audio PII are out of scope.
3. **Rule/neural boundary & scope:** Built-in rules alone catch only `~0.59` of free-form prose PII (`rules-llm`) and `~0.21` in `high_precision` mode (`rust-cli-rules`). Always pair with a neural detector for unrestricted prose.
4. **No universal safety or compliance guarantee:** These results come from public/synthetic English benchmarks and synthetic zero-PII templates. They are **not** GDPR/HIPAA/PDPA certification, a universal safety rate, or a differential privacy guarantee.
5. **ONNX Runtime dylib:** Standalone `privacy-engine-rs` dynamically loads `libonnxruntime.so` via `ORT_DYLIB_PATH` (not statically bundled). `base-ettin-17m` requires FP32 (`71.28 MB`) until QAT/static quantization solves ModernBERT outlier degradation.
