# Model Card: `base-ettin-17m-v2` (Tier 2 — QAT Cased ModernBERT `Ettin-17M` BIO-71)

- **Architecture:** `onnx-transformer-v1` fine-tuned `jhu-clsp/ettin-encoder-17m@refs/pr/5` (**cased** ModernBERT, 16,881,479 total params, 3,429,703 trainable with `--freeze-layers 1`, 71 BIO tags, `has_token_type_ids=False`)
- **Recommended artifact:** **`base-ettin-17m-v2-i8`** (`59.58 MB` `dynamic_selective` INT8 after 1 QAT epoch) — beats FP32 on every OOD PII panel at lower latency and lower RAM.
- **Alternative artifact:** `base-ettin-17m-v2-fp32` (`67.70 MB` pre-QAT FP32 reference, higher Panel G clean preservation `0.579` vs `0.484`).
- **SHA-256 Pins (local release build):**
  - `i8` `model.json`: `59a223619b0a37403f83cd29ff4cc1093a078fb07b5f2915528488d2729b9d7c`
  - `i8` `detector.onnx`: `f16f2185dc44378d7ed98d5435efdc7c2cd510029c19b7365d0cdf54be03f29f`
  - `fp32` `model.json`: `f3c78fa6759b55646bb9541f796f33f8d295d4c63f755a9e4aeb9830330b50a7`
  - `fp32` `detector.onnx`: `e5efc6fe590354fe5bbb5c9ec5aeea3c5aaeda1428e7a97af9b82e70b80bf6f4`
  - Shared `tokenizer.json` (`3.58 MB`): `e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1`

## Training Recipe & Quantization Ablation

- **Data (`16,034` train / `925` dev / `925` cal):** 3,000 OpenPII + 4,000 Nemotron + 2,500 Gretel-EN + 2,500 Gravitee (1,250 kiji + 1,000 urchade + 250 privy) + 1,334 Tamarillo + 500 PII-TRACE + 2,200 clean negatives (`144` MinHash drops vs holdouts on export split).
  - *Transparency note:* Epochs 1–2 ran before replacing Python salted `hash()` with `zlib.crc32` in MinHash `_shingles`; Epoch 3 and export both used `PYTHONHASHSEED=0`. All 7 evaluation panels (A–G) were strictly excluded on every run.
- **Tied embeddings fix:** Explicitly copied `tok_embeddings.weight` from `AutoModelForMaskedLM` (`std=0.0583`).
- **QAT:** 1 lightweight STE fake-quant epoch (`5,000` stride-sampled docs, `act_clip=12.0`, 24 trainable Linear layers wrapped) -> `dev score=0.9574` (`clean=1.000`). Pre-QAT `out_fp32` preserved (`parity=2.20e-5`).
- **INT8 candidates on `cal` (FP32 `67.70 MB`: `span=0.9555, crit=0.9826, clean=1.000, f1=0.9433`):**
  - `static_qdq_p9999` / `static_qdq_selective`: failed pre-fix variable-length Percentile calibration (fixed before `ettin-32m`).
  - `dynamic_matmul` (`56.18 MB`): `span=0.8285, clean=0.9333, f1=0.8921`
  - `dynamic_matmul_gather` (`17.50 MB`): `span=0.8170, clean=0.9600, f1=0.8896`
  - **`dynamic_selective` (`59.58 MB`, selected, lossless gate PASSED):** `span=0.9511, crit=0.9702, clean=1.000, f1=0.9388` (keeps classifier/head and `Wo`/output projections in FP32).

## Measured 7-Panel Python Results (`2,285` docs, 1 CPU thread)

- **`base-ettin-17m-v2-i8` (`250.1 MB` RSS, `12.5 ms` A p50):** `A=0.975, B=0.891, D=0.971, E=0.997, F=0.994, Ccln=0.985, Gcln=0.484` | **#1 5-panel macro PII: `0.9657`** · Macro critical: **`0.9877`**
- **`base-ettin-17m-v2-fp32` (`271.5 MB` RSS, `15.1 ms` A p50):** `A=0.969, B=0.854, D=0.951, E=0.990, F=0.990, Ccln=0.990, Gcln=0.579` | Macro PII: `0.9509` · Macro clean: **`0.7844`**

## Attribution & Licences

- Code: Apache-2.0. Base encoder: MIT (`jhu-clsp/ettin-encoder-17m@refs/pr/5`).
- Strictly permissive upstream datasets (same list as [`nano-v3-i8.md`](nano-v3-i8.md)).

## Limitations

- Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
- QAT + `dynamic_selective` INT8 raised OOD PII recall sharply vs FP32 (`+3.7 pts` Panel B, `+2.0 pts` Panel D) at the cost of lower Panel G real-clean unchanged rate (`0.484` vs `0.579`).
