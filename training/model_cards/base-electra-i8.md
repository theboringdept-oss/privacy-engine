# Model Card: `base-electra-i8` (Tier 2 — Uncased `ELECTRA-small` BIO-71)

- **Architecture:** `onnx-transformer-v1` fine-tuned `google/electra-small-discriminator` (12L `H=256`, uncased WordPiece, 13,501,255 params, 6,369,351 trainable with `--freeze-layers 4`, 71 BIO tags)
- **Quantization:** Dynamic INT8 (`MatMul+Gather`), ~14.95 MB on disk (including `tokenizer.json`), ~148 MB Peak RSS
- **Runtime:** CPU-only via `onnxruntime` + `tokenizers` + `numpy` (zero PyTorch at inference)
- **Intended use:** Balanced general-English PII masking with very low false positives on clean business/technical prose (`Panel C`: `0.995` untouched, `0.0001` FP char rate).

## Training Recipe

- 5,000 OpenPII English train + 5,000 Nemotron-PII train + 2,000 synthetic zero-PII negatives (disjoint from Panel C).
- Excluded all 1,200 SHA-256 digests of Panels A, B, and C.
- 3 epochs FP32 on 4 CPU cores (~21.5 min total), `encoder_lr=3e-4`, `head_lr=1.5e-3`, `outside_weight=0.85`, `critical_boost=1.20`.
- Decoder calibrated strictly on `cal` split (`temperature=0.85`, `threshold=0.35`).

## Attribution & Licences

- Code & base encoder: Apache-2.0 (`google/electra-small-discriminator` @ `refs/pr/2` safetensors)
- Upstream training corpora (declared CC BY 4.0):
  - `ai4privacy/pii-masking-openpii-1.5m` @ `a785eb528e28be2693c3718a27e066970de5dadb`
  - `nvidia/Nemotron-PII` @ `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`

## Honest Limitations

- Uncased vocabulary loses capitalization cues, which weakens recall on unseen organisation names in out-of-distribution finance text (Gretel Panel B misses dominated by `organisation`).
- Evaluated on public/synthetic English benchmarks only. Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
