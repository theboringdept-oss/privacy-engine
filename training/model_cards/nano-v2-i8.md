# Model Card: `nano-v2-i8` (Tier 1 — Fast / Edge Native ONNX `Tagger`)

- **Architecture:** `source-token-v1` / `onnx-17` dilated `Tagger` (`large_v2`, 3,459,461 parameters, dilations `(1, 2, 4, 1)`, 4 weight-tied passes)
- **Quantization:** Dynamic INT8 (`MatMul+Gather`), ~4.24 MB on disk, ~94 MB Peak RSS
- **Runtime:** CPU-only via `onnxruntime` + `numpy` (zero PyTorch at inference)
- **Intended use:** High-throughput, low-memory local PII filtering paired with `high_precision` rules (`Policy.rule_mode="auto"`).

## Training Recipe

- 12,000 OpenPII English train + 12,000 Nemotron-PII train + 6,000 synthetic zero-PII negatives (24 templates, strictly disjoint from evaluation Panel C).
- Excluded all 1,200 SHA-256 digests of Panels A, B, and C.
- 6 epochs on 4 CPU cores (~6.2 min), AdamW (`lr=2.5e-3`), `outside_weight=0.80`, `critical_boost=1.25`.
- Decoder calibrated strictly on `cal` split (`temperature=0.85`, `floor=0.36`, `risk_cut=0.86`).

## Attribution & Licences

- Code: Apache-2.0
- Upstream training corpora (declared CC BY 4.0):
  - `ai4privacy/pii-masking-openpii-1.5m` @ `a785eb528e28be2693c3718a27e066970de5dadb`
  - `nvidia/Nemotron-PII` @ `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`

## Honest Limitations

- Hashed non-pretrained lexical embeddings struggle to distinguish unseen capitalized product/feature names from real person or organisation names (`Panel C` clean unchanged rate: `0.775`, `fp_char_rate=0.0116`). For general prose requiring >99% clean-text preservation, prefer Tier 2 (`base-electra-i8` or `base-ettin-17m-i8`).
- Evaluated on public/synthetic English benchmarks only. Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
