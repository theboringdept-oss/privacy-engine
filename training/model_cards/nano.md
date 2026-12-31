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
  - redaction
  - privacy-engine
---

# `privacy-engine-nano` (`nano` · 3.5M params · 4.24 MB)

**Role:** High-volume logs & telemetry firehose (also Stage 2 of the optional Rust cascade).
*Former pre-release name: `nano-v4-i8` (`v0.3`)*

Tier 1 ultra-fast custom dilated CNN (`onnx-17` / `source-token-v1`, `3,459,461` params, `MatMul+Gather` dynamic INT8).

- **Download:** `4.24 MB` (`detector.onnx` + `model.json`; zero PyTorch required)
- **Peak RAM (RSS):** `93.6 MB` Python · `99.6 MB` Rust CLI
- **CPU Speed (Panel A p50, 1 thread):** `4.7 ms` Python · **`2.16 ms` Rust CLI** (**`1,078.0 docs/s`** on 4 cores)
- **SHA-256 Pins:**
  - `model.json`: `a7bc1dce30244c026444ce577fe5d178f8476ee451bfc171883437c1fa9fa18e`
  - `detector.onnx`: `1a84d94f44c94f9fe50b1a59e2e3a746f784e7603a4e3ac65b10901e4f05e116`

## 8-Panel Held-Out Results (`2,585` English Docs)

| Runtime | A (p50) | B | D | E | F | C Cln | G Cln (FP) | H Cln (FP) | **mSpan** | **mCrit** | **mCln** |
|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|
| Python (1t) | 0.954 (4.7 ms) | 0.835 | 0.844 | 0.942 | 0.963 | 0.745 | 0.621 (0.0239) | 0.883 (0.0049) | 0.9076 | 0.9597 | 0.7498 |
| Rust CLI (1t) | 0.961 (2.16 ms) | 0.830 | 0.844 | 0.942 | 0.962 | 0.745 | 0.621 | 0.883 | 0.9078 | 0.9620 | 0.7498 |

## Training & Verification

- **Data (`32,317` train / `1,150` dev / `1,150` cal):** `6,500` OpenPII EN + `8,000` Nemotron-PII + `4,000` Gretel-EN + `4,000` Gravitee (`kiji`/`urchade`/`privy`; **excluded** `gretelai` finance) + `1,317` Tamarillo + `500` PII-TRACE + **`3,500` screened real zero-PII prose** (IETF RFCs, Rust Book, FastAPI, NumPy, Python stdlib docs, `cosmopedia-100k`) + **`2,000` operational hard negatives** (versions, licenses, hashes, SKUs — no dates/times/IPv4s) + `2,500` synthetic clean negatives.
- **Deduplication:** Excluded all `2,519` unique Panel A–H SHA-256 digests plus deterministic `zlib.crc32` MinHash LSH (`threshold=0.75`, `206` drops).
- **Recipe:** 6 epochs, `batch_size=32`, `lr=2.5e-3`, `outside_weight=0.85`, `critical_boost=1.25`, `org_boost=1.35`; calibrated on `cal` (`temperature=0.85`, `floor=0.36`, `risk_cut=0.78`).
- **Parity:** PyTorch vs ONNX FP32 max diff `5e-6`. `cal` FP32 `f1=0.9434` → INT8 `f1=0.9433`.

## Quick Usage

```python
from privacy_engine import PrivacyEngine

engine = PrivacyEngine(model="nano")  # legacy alias: "nano-v4-i8"
res = engine.protect("Email alice@example.invalid about card 4111-1111-1111-1111.")
print(res.require())
res.session.close()
```

## Attribution & Limitations

- Code & weights: Apache-2.0. Permissive upstream corpora only (CC BY 4.0 OpenPII/Nemotron, Apache-2.0 Gretel-EN/`cosmopedia-100k`, MIT/BSD/PSF docs; no `CC BY-NC`/`ND` datasets).
- English-only, text-only. As a small non-pretrained CNN, `nano` trades some accuracy and clean preservation (`C=0.745, G=0.621`) for `2 ms` CPU speed and `<100 MB` RAM; for general prose, use **`privacy-engine-base`** (`model="base"`). Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
