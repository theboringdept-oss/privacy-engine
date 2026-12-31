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

# `privacy-engine-pro` (`pro` · 32.1M params · 102.2 MB)

**Role:** Max recall & safety — highest accuracy across all 5 PII panels and lowest Panel H false-positive char rate (`0.06%`).
*Former pre-release name: `base-ettin-32m-v2-i8` (`v0.3`)*

Tier 2 cased ModernBERT (`jhu-clsp/ettin-encoder-32m`, `32,058,311` params, 71-tag BIO, QAT + `dynamic_selective` INT8).

- **Download:** `102.18 MB` `detector.onnx` + `3.58 MB` `tokenizer.json` + `model.json` (zero PyTorch required)
- **Peak RAM (RSS):** `372.6 MB` Python · **`303.7 MB` Rust CLI**
- **CPU Speed (Panel A p50, 1 thread):** `27.5 ms` Python · **`24.64 ms` Rust CLI** (`108.3 docs/s` on 4 cores)
- **SHA-256 Pins:**
  - `model.json`: `927a5aa2638db48750b0c1348afc5fec64bc5c54a76b80fe083461f9b1e48757`
  - `detector.onnx`: `5401ef52f591ee4c261ca105efb2c57407651f0a912ad80f58996b82a2b8c0cd`
  - `tokenizer.json`: `e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1`

## 8-Panel Held-Out Results (`2,585` English Docs)

| Runtime | A (p50) | B | D | E | F | C Cln | G Cln (FP) | H Cln (FP) | **mSpan** | **mCrit** | **mCln** |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| Python (1t) | 0.970 (27.5 ms) | **0.911** | **0.967** | **0.989** | **0.998** | 0.995 | 0.768 (0.0125) | **0.967 (0.0006)** | **0.9668** | **0.9939** | 0.9100 |
| Rust CLI (1t) | 0.977 (24.64 ms) | 0.906 | **0.967** | **0.989** | **0.998** | 0.995 | 0.768 | **0.967** | **0.9673** | 0.9918 | 0.9100 |

Compared to the earlier `v1` run, `pro` improved on **every axis simultaneously**: macro PII (`0.9647 → 0.9668` Py / `0.9673` Rust), macro critical recall (`0.9888 → 0.9939` Py), Panel B (`0.901 → 0.911`), Panel F (`0.993 → 0.998`), Panel C (`0.985 → 0.995`), Panel G (`0.558 → 0.768`, **`+21.0 pts`**), and Panel H (`0.903 → 0.967`, lowest FP char rate of our evaluated models at **`0.0006`**).

## Training & Verification

- **Warm-start + QAT:** Continual fine-tuning from `base-ettin-32m-fp32` (`1` epoch, `--freeze-layers 4`, `bf16`, `outside_weight=0.87`, `critical_boost=1.25`, `org_boost=1.35`) + 1 lightweight STE fake-quant QAT epoch (`4,500` docs, `act_clip=12.0`).
- **Data (`15,100` train / `1,150` dev / `1,150` cal):** Permissive multi-domain PII + `2,500` screened real zero-PII prose + `1,200` operational hard negatives + `1,200` synthetic clean negatives. Excluded all Panel A–H digests + MinHash LSH (`threshold=0.75`, `91` drops).
- **Parity & INT8 gate:** PyTorch vs ONNX FP32 max diff `3.6e-5`. `cal` FP32 `span=0.9403, crit=0.9798, clean=0.9894, f1=0.9416` → `dynamic_selective` (`102.18 MB`) **`span=0.9544 (+1.41), crit=0.9854 (+0.56), clean=0.9814, f1=0.9405`** (`PASS`, `temperature=0.85, threshold=0.35`).

## Quick Usage

```python
from privacy_engine import PrivacyEngine

engine = PrivacyEngine(model="pro")  # legacy alias: "base-ettin-32m-v2-i8"
res = engine.protect("Contact Alice Tan at Acme Corp via alice@example.invalid.")
print(res.require())
res.session.close()
```

## Attribution & Limitations

- Backbone: MIT (`jhu-clsp/ettin-encoder-32m`); SDK & training code: Apache-2.0. Permissive upstream corpora only (no `CC BY-NC`/`ND` sets).
- English-only, text-only; ~2× slower than `privacy-engine-base` (`model="base"`). Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
