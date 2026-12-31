# Model Card: `base-electra-v2-i8` (Tier 2 — Multi-Domain `ELECTRA-small` BIO-71 INT8)

- **Architecture:** `onnx-transformer-v1` fine-tuned `google/electra-small-discriminator@refs/pr/2` (12L `H=256`, uncased, 13,501,255 total params, 5,579,591 trainable with `--freeze-layers 5`, 71 BIO tags)
- **Quantization:** Dynamic INT8 (`MatMul+Gather`), **`14.29 MB`** (`detector.onnx`) + `0.71 MB` (`tokenizer.json`)
- **Runtime:** CPU-only via `onnxruntime` + `tokenizers` + `numpy` (or Rust CLI; zero PyTorch at inference)
- **SHA-256 Pins (local release build):**
  - `model.json`: `1526e7446c79fdd628e3498c901700bfa3f2d01ac4b1351a909ef65dd06e3f81`
  - `detector.onnx`: `a58ad392ec310fa68874eb603c96012700b0693a588af00a522761bc25b6a168`
  - `tokenizer.json`: `8b79639ec74b46604e730f505186eaafb1006d2fd00f2c4930d168bb7f894680`

## Training Recipe & Quantization Ablation

- **Data (`10,700` train / `925` dev / `925` cal, deterministic `crc32` MinHash dedup, `79` drops vs holdouts):** 1,800 OpenPII + 2,500 Nemotron + 1,800 Gretel-EN + 1,800 Gravitee (900 kiji + 720 urchade + 180 privy) + 1,000 Tamarillo + 400 PII-TRACE + 1,400 clean negatives.
- **Hyperparameters:** 3 epochs (`bf16=True`), `--freeze-layers 5`, `batch_size=32`, `encoder_lr=2e-4`, `head_lr=1e-3`, `outside_weight=0.85`, `critical_boost=1.25`, `org_boost=1.35`.
- **Calibrated decoder (`cal`):** `temperature=0.85`, `threshold=0.35`. Parity max diff: `1.39e-5`.
- **5-way INT8 comparison on `cal` (FP32 `54.28 MB`: `span=0.9277, crit=0.9627, clean=1.000, f1=0.9501`):**
  - `static_qdq_p9999` (`26.33 MB`): `span=0.7048, f1=0.9012`
  - `static_qdq_selective` (`38.04 MB`): `span=0.5455, f1=0.8627`
  - `dynamic_selective` (`37.94 MB`): `span=0.9254, f1=0.9498`
  - `dynamic_matmul` (`26.21 MB`): `span=0.9244, f1=0.9507`
  - **`dynamic_matmul_gather` (`14.29 MB`, selected, lossless gate PASSED):** `span=0.9247, crit=0.9615, clean=1.000, f1=0.9497`

## Measured 7-Panel Python Results (`2,285` docs, 1 CPU thread, `186.6 MB` RSS)

- **Panel A:** `0.967` (`18.3 ms` p50) · **Panel B (OOD finance):** **`0.913`** (+3.8 pts vs Phase 2 `base-electra-i8`!)
- **Panel D (hard):** `0.954` (+1.1 pts) · **Panel E (CEE):** `0.990` (+0.9 pts) · **Panel F (agentic OOD):** `0.988` (+1.4 pts)
- **Panel C (clean):** `0.975` · **Panel G (real clean):** **`0.558`** (+4.2 pts)
- **5-panel macro PII span coverage:** **`0.9625`** · **Macro critical:** **`0.9845`** · **Macro clean:** **`0.7664`**

## Attribution & Licences

- Code + base encoder: Apache-2.0 (`google/electra-small-discriminator@refs/pr/2`).
- Strictly permissive upstream datasets (same list as [`nano-v3-i8.md`](nano-v3-i8.md); no `CC BY-NC` / `ND`, no `cisco_0`, no holdout overlap).

## Limitations

- Uncased tokenizer drops casing signals for ambiguous short proper nouns vs common words.
- Best **smallest-disk** default (`15.0 MB` total); for maximum speed on CPU prefer `base-ettin-17m-v2-i8`, and for highest critical recall prefer `base-ettin-32m-i8`.
- Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
