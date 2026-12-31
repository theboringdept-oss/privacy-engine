# Model Card: `nano-v3-i8` (Tier 1 — Multi-Domain Dilated `large_v2` INT8)

- **Architecture:** `onnx-17` / `source-token-v1` dilated CNN (`(1, 2, 4, 1)`, 3,459,461 params, 69 output heads)
- **Quantization:** Dynamic INT8 (`MatMul+Gather`), **`4.24 MB`** on disk (`detector.onnx` + `model.json`)
- **Runtime:** CPU-only via `onnxruntime` + `numpy` (or standalone Rust CLI `privacy-engine-rs`; zero PyTorch at inference)
- **SHA-256 Pins (local release build):**
  - `model.json`: `f4dd991a70e2ca9239cd2e8b845635cafbf0af5ba9b0d24b71472f133faee4c2`
  - `detector.onnx`: `771f368b39cfe8365eade150098199d3a6d51ab5d49bb434a0de9d3dc1acaf7a`

## Training Recipe & Verification

- **Data (`28,830` train / `925` dev / `925` cal):** 6,500 OpenPII EN + 8,000 Nemotron-PII + 4,000 Gretel-EN + 4,000 Gravitee (2,000 kiji + 1,600 urchade + 400 privy; **excluded** `gretelai/synthetic_pii_finance_multilingual` & `gretelai/gretel-pii-masking-en-v1` duplicates) + 1,330 Tamarillo + 500 PII-TRACE + 4,500 synthetic clean negatives.
- **Deduplication:** Excluded all 2,219 held-out panel digests plus MinHash LSH (`threshold=0.75`, 154 near-duplicate drops against holdouts). `cisco_0` excluded due to unlabelled `person`/`organisation` spans.
- **Hyperparameters:** 6 epochs, `batch_size=32`, `lr=2.5e-3`, `outside_weight=0.80`, `critical_boost=1.25`, `org_boost=1.35`.
- **Calibrated decoder (`cal`):** `temperature=0.85`, `floor=0.36`, `risk_cut=0.78`.
- **PyTorch vs ONNX FP32 parity:** `5.72e-6`. `cal` FP32 `span=0.9244, crit=0.9627, clean=1.000, f1=0.9473` → INT8 `span=0.9244, crit=0.9627, clean=1.000, f1=0.9473`.

## Measured 7-Panel Python Results (`2,285` docs, 1 CPU thread, `93.1 MB` RSS)

- **Panel A (in-dist):** `0.961` (`4.3 ms` p50) · **Panel B (OOD finance):** `0.859` (+3.5 pts vs `nano-v2-i8`)
- **Panel D (hard):** `0.863` · **Panel E (CEE UK/US):** `0.958` · **Panel F (agentic OOD):** `0.976` (FP char `0.0655`, -63% vs `nano-v2-i8`)
- **Panel C (synthetic clean):** `0.705` · **Panel G (real clean):** `0.474` (+6.4 pts vs `nano-v2-i8`)
- **5-panel macro PII span coverage:** `0.9233` · **Macro critical:** `0.9622`

## Attribution & Licences

- Code: Apache-2.0.
- Strictly permissive upstream corpora (no `CC BY-NC` / `ND` sets):
  - `ai4privacy/pii-masking-openpii-1.5m` (CC BY 4.0) @ `a785eb528e28be2693c3718a27e066970de5dadb`
  - `nvidia/Nemotron-PII` (CC BY 4.0) @ `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`
  - `gretelai/gretel-pii-masking-en-v1` (Apache-2.0)
  - Gravitee permissive subsets: `DataikuNLP/kiji-pii-training-data`, `urchade/synthetic-pii-ner-mistral-v1`, `beki/privy`
  - Tamarillo Qwen3 PII train & PII-TRACE train (permissive English splits)

## Limitations

- Hashed token CNN loses contextual nuance on clean prose (`C=0.705, G=0.474`); use as a fast Stage-2 cascade filter ahead of `base-ettin-17m-v2-i8` / `base-ettin-32m-i8` or when `< 100 MB` RAM and `< 3 ms` Rust latency are paramount.
- Panel E critical slipped vs `nano-v2-i8` (`0.925` vs `0.989`). Not a regulatory certification, universal safety rate, or differential privacy guarantee.
