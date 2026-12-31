# Two-Tier Native ONNX Training & Export Kit

This folder contains standalone PyTorch training, calibration, parity-checking,
and ONNX opset-17 export pipelines for both native CPU detector families:

1. **Tier 1 (`onnx-17` / `source-token-v1`) — `NativeOnnxDetector`:**
   `model.py` (`small`, `regular`, `large`, and dilated `large_v2`),
   `train_nano.py`, and `export.py`.
2. **Tier 2 (`onnx-transformer-v1`) — `NativeTransformerDetector`:**
   `train_transformer.py` fine-tuning small Apache-2.0 / MIT pretrained encoders
   (default: `google/electra-small-discriminator`) into 71-tag BIO ONNX graphs
   requiring zero PyTorch at inference time.

Shared dataset loading, canonical 36-category label mapping, digest-excluded
`train`/`dev`/`cal` splitting, and 24-template zero-PII clean negatives live in
`data.py`. Binary `.onnx`, `.npz`, and `.pt` checkpoints are excluded from git.

## Supported Architectures

| Model / Preset | Format | Parameters | Dilations / Layers | Disk (Selected) | Measured 5-Panel mSpan / C Cln / A p50 |
|---|---|---:|---|---:|---|
| `small` | `onnx-17` | 359,365 | `(1, 1, 1, 1)` | — | — |
| `regular` | `onnx-17` | 900,565 | `(1, 1, 1, 1)` | ~1.09 MB | legacy baseline |
| `large` | `onnx-17` | 3,459,461 | `(1, 1, 1, 1)` | ~4.23 MB | legacy baseline |
| `nano-v2-i8` (`large_v2`) | `onnx-17` | 3,459,461 | `(1, 2, 4, 1)` | 4.24 MB (INT8) | `0.9192` / `0.775` / `4.2 ms` |
| **`nano-v3-i8`** (`--multi-domain`) | `onnx-17` | 3,459,461 | `(1, 2, 4, 1)` | **4.24 MB** (INT8) | `0.9233` / `0.705` / **`4.3 ms`** (`2.01 ms` Rust) |
| **`nano`** *(was `nano-v4-i8`)* | `onnx-17` | 3,459,461 | `(1, 2, 4, 1)` | **4.24 MB** (INT8) | `0.9076` / `0.745` / `0.883 H` / **`2.16 ms` Rust** |
| `base-electra-i8` | `onnx-transformer-v1` | 13,501,255 | 12L `H=256` uncased | 14.95 MB (INT8) | `0.9501` / `0.995` / `19.9 ms` |
| `base-electra-v2-i8` (`--multi-domain`) | `onnx-transformer-v1` | 13,501,255 | 12L `H=256` uncased | 14.29 MB (MM+G) | `0.9625` / `0.975` / `18.3 ms` |
| **`mini`** *(was `base-electra-v3-i8`)* | `onnx-transformer-v1` | 13,501,255 | 12L `H=256` uncased | **14.29 MB** (MM+G) | `0.9596` / **`1.000`** / **`0.973 H`** / `16.2 ms` Rust |
| `base-ettin-17m-fp32` | `onnx-transformer-v1` | 16,881,479 | ModernBERT cased, MIT | 71.28 MB (FP32) | `0.9444` / **`1.000`** / `14.2 ms` |
| `base-ettin-17m-v2-i8` (QAT + sel.) | `onnx-transformer-v1` | 16,881,479 | ModernBERT cased, MIT | 59.58 MB (sel. INT8) | `0.9657` / `0.985` / `12.5 ms` |
| **`base`** *(was `base-ettin-17m-v3-i8`)* | `onnx-transformer-v1` | 16,881,479 | ModernBERT cased, MIT | **59.58 MB** (sel. INT8) | `0.9576` / **`1.000`** / **`0.9938 crit`** / **`9.07 ms` Rust** |
| `base-ettin-32m-i8` (QAT + sel.) | `onnx-transformer-v1` | 32,058,311 | 10L `H=384` cased, MIT | 102.18 MB (sel. INT8) | `0.9647` / `0.985` / `26.9 ms` |
| **`pro`** *(was `base-ettin-32m-v2-i8`)* | `onnx-transformer-v1` | 32,058,311 | 10L `H=384` cased, MIT | **102.18 MB** (sel. INT8) | **`0.9668`** / `0.995` / **`0.9939 crit`** / **`0.967 H`** |

**Phase 5 / 5.5 training additions:**
- `--multi-domain` builds strictly permissive English splits (OpenPII, Nemotron, Gretel-EN, Gravitee permissive subsets `kiji`/`urchade`/`privy` excluding `gretelai/synthetic_pii_finance_multilingual`, Tamarillo, PII-TRACE, synthetic clean negatives) with deterministic `zlib.crc32` 64-hash LSH MinHash deduplication (`threshold=0.75`) against all 8 holdout panels (A–H).
- [`fetch_clean_prose.py`](fetch_clean_prose.py) curates strictly screened zero-PII real English prose (`5,067` train docs + `300` disjoint Panel H docs) from IETF RFCs, `rust-lang/book`, `fastapi/fastapi`, `numpy/numpy`, Python 3.12 stdlib docs, `pallets/flask`, `scikit-learn`, and `cosmopedia-100k` (static + `high_precision_rules` + no dates/times + dual-model consensus filter + MinHash 0.75).
- `--n-real-clean`, `--n-hard-neg` (`generate_hard_operational_negatives`, excluding dates/times/IPv4s), `--init-from <pytorch_model.pt>` (warm-start continual fine-tuning), and real-clean-aware `clean_floor_cal` prevent calibration cliff penalties when real prose is present.
- `--qat-epochs 1 --qat-act-clip 12.0 --qat-max-docs N` runs lightweight STE fake-quantization-aware training on trainable encoder `Linear` layers **after** exporting pre-QAT `out_fp32`, then evaluates 5 INT8 candidates on `cal`. Keeping `classifier`/head and `Wo`/output projections in FP32 (`dynamic_selective`) **solved ModernBERT INT8 degradation** and beat FP32 on OOD PII panels.
- Model cards with exact `TheBoringDept` SHA-256 pins live in [`model_cards/`](model_cards/) ([`nano.md`](model_cards/nano.md), [`mini.md`](model_cards/mini.md), [`base.md`](model_cards/base.md), [`pro.md`](model_cards/pro.md)). See [../benchmarks/RESULTS.md](../benchmarks/RESULTS.md) for full 8-panel metrics and limitations.

## Train & Export Tier 1 (`nano-v2`, 3.46M Dilated `Tagger`)

```sh
pip install -e ".[train]"
python -m training.train_nano \
  --preset large_v2 \
  --n-openpii 12000 --n-nem 12000 --n-clean 6000 \
  --epochs 6 --batch-size 32 --lr 2.5e-3 \
  --outside-weight 0.80 --critical-boost 1.25 --threads 4 \
  --out-fp32 local/models/nano-v2 --out-i8 local/models/nano-v2-i8
```

`train_nano.py` excludes held-out panel digests, merges adjacent non-honorific
`person` spans (fixing OpenPII `GIVENNAME`/`SURNAME` splitting), calibrates
`(temperature, floor, risk_cut)` strictly on `cal`, checks PyTorch vs ONNX FP32
parity (`< 2e-3`), and compares `MatMul+Gather` vs `MatMul`-only dynamic INT8.

## Train & Export Tier 2 (`base-electra`, Apache-2.0 Encoder)

```sh
python -m training.train_transformer \
  --model-id google/electra-small-discriminator --revision refs/pr/2 \
  --name base-electra \
  --n-openpii 5000 --n-nem 5000 --n-clean 2000 \
  --max-length 256 --stride 192 --epochs 3 --batch-size 32 \
  --encoder-lr 3e-4 --head-lr 1.5e-3 \
  --outside-weight 0.85 --critical-boost 1.20 \
  --freeze-layers 4 --threads 4 \
  --resume local/models/base-electra-fp32/resume.pt \
  --out-fp32 local/models/base-electra-fp32 --out-i8 local/models/base-electra-i8
```

Flags worth noting:
- `--revision refs/pr/2` loads Hugging Face's official `SFconvertbot`
  safetensors revision with `use_safetensors=True` (no legacy pickle loading).
- `--freeze-layers 4` freezes embeddings + bottom 4 layers (`6,369,351` trainable
  params), speeding up CPU fine-tuning and preserving pretrained lexical features.
- `--resume <ckpt.pt>` and `--epochs-this-run N` save/restore model, optimizer,
  scheduler, and RNG state after each epoch.
- Exports `detector.onnx`, `tokenizer.json`, and `model.json` with SHA-256 hashes
  for both graph and tokenizer, verifies multi-length FP32 parity (`< 2e-3`), and
  compares `MatMul`-only vs `MatMul+Gather` dynamic INT8 on `cal`.

## Export an Existing `Tagger` `.npz` Checkpoint

```sh
python -m training.export path/to/large.npz ./exported-large --preset large --name native-large
python -m training.export path/to/large.npz ./exported-large-i8 --preset large --name native-large-i8 --int8
```

## Loading in `privacy-engine`

`load_native_detector()` auto-dispatches both `onnx-17` and
`onnx-transformer-v1` based on `model.json["format"]`:

```python
from privacy_engine import PrivacyEngine, Registration

engine = PrivacyEngine(
    model="./local/models/base-electra-i8",
    registration=Registration("./local/models/base-electra-i8", "<optional-manifest_sha256>"),
)
```

## Upstream Training Datasets & Attribution

The training and evaluation inputs used here are:

- **OpenPII 1.5M** by Ai4Privacy / Ai Suisse SA (declared CC BY 4.0):
  `ai4privacy/pii-masking-openpii-1.5m` @ `a785eb528e28be2693c3718a27e066970de5dadb`
- **Nemotron-PII** by NVIDIA (declared CC BY 4.0):
  `nvidia/Nemotron-PII` @ `b70ffaf5ff39e079776134c5bf4381f00a9fd1ed`
- **Gretel Finance PII (evaluation only)** (`English_test`):
  `gretelai/synthetic_pii_finance_multilingual` @ `7b844d16738527a04264f50214cb426a4cea0897`
- **ELECTRA-small discriminator (Tier 2 base weights)** (Apache-2.0):
  `google/electra-small-discriminator` @ `refs/pr/2` (safetensors)
- **Ettin Encoder 17M (Tier 2 cased ModernBERT base weights)** (MIT):
  `jhu-clsp/ettin-encoder-17m` @ `refs/pr/5` (safetensors; trained with `--org-boost 1.35 --critical-boost 1.25 --freeze-layers 1 --n-openpii 4000 --n-nem 8500 --n-clean 2500`)

No dataset rows or model weights are bundled here. If you publish trained
weights, include dataset/encoder attribution, your modification statement, and a
model card noting both coverage and **clean-text false-positive / over-masking rate**.
