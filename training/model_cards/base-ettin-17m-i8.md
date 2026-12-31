# Model Card: `base-ettin-17m-i8` (Tier 2 — Cased ModernBERT `Ettin-17M` BIO-71)

- **Architecture:** `onnx-transformer-v1` fine-tuned `jhu-clsp/ettin-encoder-17m` (7L `H=256`, **cased** ModernBERT, 16,881,479 total params, 71 BIO tags, `has_token_type_ids=False`)
- **Quantization:** Dynamic INT8 (selected on `cal` split between `MatMul`-only and `MatMul+Gather`)
- **Runtime:** CPU-only via `onnxruntime` + `tokenizers` + `numpy` (zero PyTorch at inference)
- **Intended use:** General-English PII masking preserving casing cues and trained on a Nemotron-weighted mix to improve unseen `organisation` recall.

## Training Recipe

- 4,000 OpenPII English train + 8,500 Nemotron-PII train + 2,500 synthetic zero-PII negatives (disjoint from Panel C).
- Excluded all 1,200 SHA-256 digests of Panels A, B, and C.
- Copies tied `tok_embeddings.weight` from `AutoModelForMaskedLM` before fine-tuning (working around `ModernBertForTokenClassification` dropping `decoder.weight`).
- 3 epochs FP32 on 4 CPU cores, `--freeze-layers 1`, `encoder_lr=3e-4`, `head_lr=1.5e-3`, `outside_weight=0.85`, `critical_boost=1.25`, `org_boost=1.35`.
- Decoder calibrated strictly on `cal` split. See `benchmarks/RESULTS.md` for measured numbers.

## Attribution & Licences

- Code: Apache-2.0
- Base encoder: MIT (`jhu-clsp/ettin-encoder-17m` @ `refs/pr/5` safetensors)
- Upstream training corpora (declared CC BY 4.0):
  - `ai4privacy/pii-masking-openpii-1.5m` @ `a785eb528e28be2693c3718a27e066970de5dadb`
  - `nvidia/Nemotron-PII` @ `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`

## Honest Limitations

- English-focused synthetic/public training data; performance on non-English, informal chat, or niche regulatory entities may differ substantially.
- Not a regulatory certification, universal safety guarantee, or differential privacy guarantee.
