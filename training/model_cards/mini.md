---
license: apache-2.0
language:
  - en
library_name: onnx
tags:
  - pii
  - privacy
  - ner
  - onnx
  - int8
  - cpu
  - electra
  - redaction
  - privacy-engine
---

# `privacy-engine-mini` (`mini` · 13.5M params · 14.3 MB)

**Role:** Tiny footprint — edge devices, laptops, and small containers.
*Former pre-release name: `base-electra-v3-i8` (`v0.3`)*

Tier 2 compact uncased transformer (`google/electra-small-discriminator`, `13,501,255` params, 71-tag BIO, `dynamic_matmul_gather` INT8).

- **Download:** `14.29 MB` `detector.onnx` + `0.71 MB` `tokenizer.json` + `model.json` (zero PyTorch required)
- **Peak RAM (RSS):** `187.0 MB` Python · **`131.9 MB` Rust CLI**
- **CPU Speed (Panel A p50, 1 thread):** `20.0 ms` Python · **`16.19 ms` Rust CLI** (`147.2 docs/s` on 4 cores)
- **SHA-256 Pins:**
  - `model.json`: `2762b3466d4906a78ea159079d961c819c2eba0a2b7815f4d3c861f6e7661b2b`
  - `detector.onnx`: `53ddc30cb477e968e32128ec675093ee17110efd1eace5b330b34b11a2a4755e`
  - `tokenizer.json`: `8b79639ec74b46604e730f505186eaafb1006d2fd00f2c4930d168bb7f894680`

## 8-Panel Held-Out Results (`2,585` English Docs)

| Runtime | A (p50) | B | D | E | F | C Cln | G Cln (FP) | H Cln (FP) | **mSpan** | **mCrit** | **mCln** |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| Python (1t) | 0.970 (20.0 ms) | 0.905 | 0.949 | 0.986 | 0.989 | **1.000** | **0.821 (0.0092)** | **0.973 (0.0012)** | 0.9596 | 0.9781 | **0.9315** |
| Rust CLI (1t) | 0.977 (16.19 ms) | 0.911 | 0.949 | 0.986 | 0.986 | **1.000** | **0.821** | **0.973** | **0.9618** | 0.9760 | **0.9315** |

On Panel H (`300` unseen RFC, Flask, scikit-learn, and Python stdlib docs), this `14.3 MB` model leaves **`97.3%`** of documents untouched (`0.0012` FP char rate), beating `OpenMed-Base-184M` (`97.0%`, `391.9 ms`), `Gravitee` (`94.0%`), `OpenMed-Small-44M` (`90.0%`), and `Presidio` (`47.0%`).

## Training & Verification

- **Warm-start:** Continual fine-tuning from `base-electra-v2-fp32` (`2` epochs, `--freeze-layers 5`, `bf16`, `outside_weight=0.87`, `critical_boost=1.25`, `org_boost=1.35`).
- **Data (`15,100` train / `1,150` dev / `1,150` cal):** Permissive multi-domain PII (`OpenPII`, `Nemotron-PII`, `Gretel-EN`, Gravitee `kiji`/`urchade`/`privy`, `Tamarillo`, `PII-TRACE`) + `2,500` screened real zero-PII prose + `1,200` operational hard negatives + `1,200` synthetic clean negatives. Excluded all Panel A–H digests + MinHash LSH (`threshold=0.75`, `91` drops).
- **Parity & INT8 gate:** PyTorch vs ONNX FP32 max diff `3.6e-5`. `cal` FP32 `span=0.9419, clean=0.9762, f1=0.9551` → `dynamic_matmul_gather` (`14.29 MB`) `span=0.9395, clean=0.9788, f1=0.9551` (`PASS`, `temperature=0.85, threshold=0.35`).

## Quick Usage

```python
from privacy_engine import PrivacyEngine

engine = PrivacyEngine(model="mini")  # legacy alias: "base-electra-v3-i8"
res = engine.protect("Contact Alice Tan at alice@example.invalid.")
print(res.require())
res.session.close()
```

## Attribution & Limitations

- Encoder & code: Apache-2.0 (`google/electra-small-discriminator`). Permissive upstream corpora only (no `CC BY-NC`/`ND` sets).
- Uncased vocabulary sacrifices some capitalization cues on unseen organisations compared to cased `base` / `pro` models; English-only, text-only. Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
