---
license: mit
language:
  - en
library_name: onnx
tags:
  - pii
  - privacy
  - ner
  - onnx
  - int8
  - qat
  - modernbert
  - cpu
  - redaction
  - privacy-engine
---

# `privacy-engine-base` (`base` · 16.9M params · 59.6 MB · Default)

**Role:** Recommended default — best balance of speed, recall, critical secrets, and clean text (~90% of apps).
*Former pre-release name: `base-ettin-17m-v3-i8` (`v0.3`)*

Tier 2 cased ModernBERT (`jhu-clsp/ettin-encoder-17m`, `16,881,479` params, 71-tag BIO, QAT + `dynamic_selective` INT8).

- **Download:** `59.58 MB` `detector.onnx` + `3.58 MB` `tokenizer.json` + `model.json` (zero PyTorch required)
- **Peak RAM (RSS):** `250.3 MB` Python · **`196.7 MB` Rust CLI**
- **CPU Speed (Panel A p50, 1 thread):** `12.6 ms` Python · **`9.07 ms` Rust CLI** (**`278.7 docs/s`** on 4 cores)
- **SHA-256 Pins:**
  - `model.json`: `4d4850654ae446badef4e859388f99ea5f1a9d0d652c6fafcdebf72543ba7343`
  - `detector.onnx`: `75da7eaeae67e49b55e3fbf31ce687d724aafc928742aeda58e0cee57fea7604`
  - `tokenizer.json`: `e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1`

## 8-Panel Held-Out Results (`2,585` English Docs)

| Runtime | A (p50) | B | D | E | F | C Cln | G Cln (FP) | H Cln (FP) | **mSpan** | **mCrit** | **mCln** |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| Python (1t) | 0.974 (12.6 ms) | 0.874 | 0.963 | 0.986 | 0.991 | **1.000** | **0.810 (0.0141)** | 0.960 (0.0012) | 0.9576 | **0.9938** | **0.9235** |
| Rust CLI (1t) | **0.981 (9.07 ms)** | 0.874 | 0.963 | 0.986 | **0.996** | **1.000** | **0.810** | 0.960 | **0.9598** | **0.9927** | **0.9235** |

Compared to the earlier `v2-i8` run, real everyday clean preservation (Panel G) jumped **`+32.6 pts`** (`0.484 → 0.810`), unseen technical prose (Panel H) jumped **`+7.0 pts`** (`0.890 → 0.960`), tricky safe prose (Panel C) hit **`100%` (`0.0000` FP char)**, and critical-secret recall hit **`99.38%`** (`100%` on Panels D/E/F!).

## Training & Verification

- **Warm-start + QAT:** Continual fine-tuning from `base-ettin-17m-v2-fp32` (`1` epoch, `--freeze-layers 1`, `bf16`, `outside_weight=0.90`, `critical_boost=1.25`, `org_boost=1.35`) + 1 lightweight STE fake-quant QAT epoch (`5,000` docs, `act_clip=12.0`). `dynamic_selective` keeps `classifier`/head and `Wo`/output projections in FP32 to prevent ModernBERT GeGLU/RoPE outlier collapse.
- **Data (`22,817` train / `1,150` dev / `1,150` cal):** Permissive multi-domain PII + `3,000` screened real zero-PII prose + `1,500` operational hard negatives + `1,500` synthetic clean negatives. Excluded all Panel A–H digests + MinHash LSH (`threshold=0.75`, `142` drops).
- **Parity & decoder:** PyTorch vs ONNX FP32 max diff `3.2e-5`. `cal` `dynamic_selective` (`temperature=0.85, threshold=0.35`): `span=0.9583, crit=0.9723, clean=0.9733, f1=0.9393`.

## Quick Usage

```python
from privacy_engine import PrivacyEngine

engine = PrivacyEngine(model="base")  # legacy alias: "base-ettin-17m-v3-i8"
res = engine.protect("Contact Alice Tan at Acme Corp via alice@example.invalid.")
print(res.require())
res.session.close()
```

## Attribution & Limitations

- Backbone: MIT (`jhu-clsp/ettin-encoder-17m`); SDK & training code: Apache-2.0. Permissive upstream corpora only (no `CC BY-NC`/`ND` sets).
- English-only, text-only. For highest single-model recall across all 5 PII panels (`mSpan=0.9673` Rust), see **`privacy-engine-pro`** (`model="pro"`). Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
