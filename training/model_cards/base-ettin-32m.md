# Model Card: `base-ettin-32m` (Tier 2 — QAT Cased ModernBERT `Ettin-32M` BIO-71)

- **Architecture:** `onnx-transformer-v1` fine-tuned `jhu-clsp/ettin-encoder-32m@refs/pr/3` (10L `H=384`, **cased** ModernBERT, 32,058,311 total params, 7,700,423 trainable with `--freeze-layers 4`, 71 BIO tags, `has_token_type_ids=False`)
- **Recommended artifact:** **`base-ettin-32m-i8`** (`102.18 MB` `dynamic_selective` INT8 after 1 QAT epoch) — **#1 overall critical coverage (`0.9888`)** with strong clean preservation (`0.985` C, `0.558` G).
- **Alternative artifact:** `base-ettin-32m-fp32` (`128.48 MB` pre-QAT FP32 reference).
- **SHA-256 Pins (local release build):**
  - `i8` `model.json`: `61e9b3d7b58d9750a3aa8f26906751ddfffe97806bb1b3a22de7d0c916ec0976`
  - `i8` `detector.onnx`: `de3030e5b552a6e95987194c7293a4f86d752f0e2e74c4d275116481f0cdec4e`
  - `fp32` `model.json`: `63feb7317a008eb6cf85289524ed68dac5c107d81c9780c7a970499dd3560774`
  - `fp32` `detector.onnx`: `077a8e46ff4b164c438b759427eafc4184b09b114e010d256bc58dbedf489a1c`
  - Shared `tokenizer.json` (`3.58 MB`): `e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1`

## Training Recipe & 5-Way Quantization Ablation

- **Data (`10,300` train / `925` dev / `925` cal, deterministic `crc32` MinHash dedup, `79` drops vs holdouts; bit-identical splits across all resumed epochs):** 1,800 OpenPII + 2,400 Nemotron + 1,600 Gretel-EN + 1,800 Gravitee (900 kiji + 720 urchade + 180 privy) + 1,000 Tamarillo + 400 PII-TRACE + 1,300 clean negatives.
- **Tied embeddings fix:** Explicitly copied `tok_embeddings.weight` from `AutoModelForMaskedLM` (`std=0.0545`).
- **QAT:** 1 lightweight STE fake-quant epoch (`4,500` stride-sampled docs, `act_clip=12.0`, 24 trainable Linear layers wrapped) -> `dev score=0.9465` (`clean=1.000`). Pre-QAT `out_fp32` preserved (`parity=3.49e-4`).
- **5-way INT8 comparison on `cal` (FP32 `128.48 MB`: `span=0.9426, crit=0.9774, clean=1.000, f1=0.9351`):**
  - `static_qdq_p9999` (`91.16 MB`, fixed-len 128 Percentile): `span=0.5856, crit=0.4523, clean=0.9533, f1=0.8511`
  - `static_qdq_selective` (`102.14 MB`): `span=0.9022, crit=0.9410, clean=1.000, f1=0.9313` (+31.7 pts vs full static QDQ)
  - `dynamic_matmul` (`91.18 MB`): `span=0.8452, crit=0.8555, clean=1.000, f1=0.9127`
  - `dynamic_matmul_gather` (`33.16 MB`): `span=0.8552, crit=0.8719, clean=1.000, f1=0.9142`
  - **`dynamic_selective` (`102.18 MB`, selected, lossless gate PASSED):** `span=0.9395, crit=0.9698, clean=1.000, f1=0.9353` (keeps classifier/head and `Wo`/output projections in FP32).

## Measured 7-Panel Python Results (`2,285` docs, 1 CPU thread)

- **`base-ettin-32m-i8` (`372.4 MB` RSS, `26.9 ms` A p50 — `1.43×` faster & `-74 MB` vs FP32):** `A=0.969, B=0.901, D=0.967, E=0.994, F=0.993, Ccln=0.985, Gcln=0.558` | Macro PII: **`0.9647`** · **#1 Macro critical: `0.9888`** · Macro clean: **`0.7714`**
- **`base-ettin-32m-fp32` (`446.3 MB` RSS, `38.5 ms` A p50):** `A=0.969, B=0.884, D=0.950, E=0.995, F=0.992, Ccln=0.990, Gcln=0.579` | Macro PII: `0.9581` · Macro clean: **`0.7844`**

## Attribution & Licences

- Code: Apache-2.0. Base encoder: MIT (`jhu-clsp/ettin-encoder-32m@refs/pr/3`).
- Strictly permissive upstream datasets (same list as [`nano-v3-i8.md`](nano-v3-i8.md)).

## Limitations

- Larger disk (`102.2 MB`) and RAM (`372 MB`) than `base-electra-v2-i8` (`14.3 MB` / `187 MB`) and `base-ettin-17m-v2-i8` (`59.6 MB` / `250 MB`).
- Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
