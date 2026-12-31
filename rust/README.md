# Native Rust CPU Core, CLI, HTTP Sidecar & PyO3 Accelerator (`rust/`)

Optional high-performance Rust implementation of the `privacy-engine` CPU hot
path. The Python package keeps **zero required dependencies**; the standalone
CLI (`privacy-engine-rs`), HTTP sidecar (`privacy-engine-server`), and PyO3
accelerator (`_privacy_engine_rs`) are strictly opt-in.

## Workspace Layout

| Crate | Type | Role |
|---|---|---|
| `crates/privacy-engine-core` | lib | Full-parity core: zero-alloc ASCII normalizer + NFKC offset mapper, linear-time `high_precision` & `full` DFA rules (including DB URI & `.env` secrets, case-sensitive `CAT_PERSON`), opt-in checksummed regional packs (`us`, `uk`, `eu`, `sg`), `PolicyPreset::{Llm,Redact,Strict}`, `SessionVault` + chunk-safe `StreamRestorer`, `structured` JSON/chat protection (`json` feature), durable WAL SQLite `ActionBudgetGate` (`sqlite` feature), bit-exact `source-token-v1` encoder, 24-byte `CompactFinding` decoders, zero-copy `TensorRef::from_array_view` ONNX runtime + length-sorted micro-batched `detect_batch`, and 3-stage `CascadeModel` (`onnx` feature) |
| `crates/privacy-engine-cli` | bin (`privacy-engine-rs`) | Standalone native CPU CLI & benchmark runner (`--mode rules\|onnx\|cascade`, `--merge-mode replace\|union`, `--cap-run`, `--conf-cut`, `--risk-cut`, `--preset`, `--rule-mode`, `--regions`, `--bench-panel`), **`3.8 MB`** stripped |
| `crates/privacy-engine-server` | bin (`privacy-engine-server`) | Standalone `axum 0.8` + `tokio 1` HTTP sidecar with bundled SQLite (`GET /health`, `POST /v1/protect`, `/v1/protect/batch`, `/v1/messages/protect`, `/v1/restore`, `DELETE /v1/sessions/{session_id}`, `/v1/budget/execute`), configurable `--session-ttl-secs` idle expiry (default `900s`; `0` disables), graceful shutdown, **`6.4 MB`** stripped |
| `crates/privacy-engine-py` | cdylib (`_privacy_engine_rs`) | Minimal (`default-features = false`) PyO3 `0.29.3` accelerator (`2.3 MB`): zero-boxing byte-buffer encoder/decoders, `normalize_ascii_check`, `scan_high_precision`, `scan_regions`, `restore_with_vault`, `restore_stream_chunks` (100% safe Rust; no `unsafe`) |

## Packaging & Sidecar Deployment

- **Python accelerator wheel (`maturin`):** [`pyproject.toml`](pyproject.toml) targeting `crates/privacy-engine-py/Cargo.toml`.
- **Docker sidecar:** [`Dockerfile.sidecar`](Dockerfile.sidecar) (multi-stage builder → non-root `debian:bookworm-slim` with `/health` check).
- **Reproducible release artifacts + SHA-256 sums:** [`scripts/package_release.sh`](scripts/package_release.sh) (outputs to `local/dist-rust/`). Run it as `bash scripts/package_release.sh` from `rust/`; the published file is not marked executable.

### Sidecar HTTP Endpoints (`privacy-engine-server`)

| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness check returning `{"status":"ok","mode":"...","version":"..."}` |
| `POST /v1/protect` | Protect a single text (`preset`, `rule_mode`, `regions`, optional `session_id` vaulting) |
| `POST /v1/protect/batch` | Parallel (`rayon`) or micro-batched (`detect_batch`) multi-document protection |
| `POST /v1/messages/protect` | Protect chat message arrays sharing a `session_id` vault |
| `POST /v1/restore` | Restore single `text` or streaming `chunks` (`StreamRestorer`) while re-masking residual PII (`404` if missing or expired) |
| `DELETE /v1/sessions/{session_id}` | Immediately drop a session's in-memory vault (`200` with `{"deleted":true,...}`, or `404` if unknown/expired) |
| `POST /v1/budget/execute` | Atomic SQLite WAL Layer 2 disclosure budget reservation + commit (`503` if ledger unconfigured) |

**Session lifetime:** Idle session vaults expire automatically after `--session-ttl-secs` (default **`900`** seconds / 15 minutes; pass `0` to disable idle expiry). Expired sessions are evicted lazily on session-scoped requests and by a background reaper every 60 seconds. Call `DELETE /v1/sessions/{session_id}` as soon as a request or conversation ends to clear original values immediately.

### Phase 5.5 Standalone CLI & Tuned 3-Stage Cascade Highlights (`2,585` Docs)

Tuned cascade defaults: `--merge-mode replace` (Transformer overrides Stage-2 false positives; `--merge-mode union` opt-in max recall), `--conf-cut 0.78`, `--risk-cut 0.80`, `--cap-run 3`.

- **`rust-pro` (`32.1M`):** `303.7 MB` RSS, `24.64 ms` Panel A p50 (`108.3 docs/s` 4-core), **`mSpan=0.9673`**, `mCrit=0.9918`, `C=0.995`, `G=0.768`, `H=0.967` (`0.0006` FP char)
- **`rust-mini` (`13.5M`):** **`131.9 MB`** RSS, `16.19 ms` Panel A p50 (`147.2 docs/s` 4-core), `mSpan=0.9618`, **`C=1.000`, `G=0.821`, `H=0.973`** (`mCln=0.9315`)
- **`rust-base` (`16.9M`):** `196.7 MB` RSS, **`9.07 ms`** Panel A p50 (**`278.7 docs/s`** 4-core), `mSpan=0.9598`, **`mCrit=0.9927`**, `C=1.000`, `G=0.810`, `H=0.960`
- **`rust-nano` (`3.5M`):** **`99.6 MB`** RSS, **`2.16 ms`** Panel A p50 (**`1,078.0 docs/s`** 4-core), `H=0.883`
- **`rust-cascade-base-replace` (`nano → base`):** `203.3 MB` RSS, **`8.61 ms`** A p50 (`246.5 docs/s` 4-core), `mCrit=0.9914`, `C=0.965`, `G=0.747`, `H=0.947`, **`esc=58.87%`** (down from `91.35%`)
- **`rust-cascade-base-union` (`nano → base`):** `203.3 MB` RSS, **`7.58 ms`** A p50 (`257.2 docs/s` 4-core), **`mCrit=0.9945`**, `mSpan=0.9534`, `esc=58.87%`
- **`rust-cascade-pro-replace` (`nano → pro`):** `310.6 MB` RSS, **`18.25 ms`** A p50 (`112.2 docs/s` 4-core), `mSpan=0.9514`, `mCrit=0.9910`, `C=0.960`, `G=0.726`, `H=0.950`, `esc=58.87%` (full tables in [`../benchmarks/RESULTS.md`](../benchmarks/RESULTS.md)).

## Build Profiles & Hardware Tuning

Configured in [`Cargo.toml`](Cargo.toml):
- `[profile.release]`: `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`
- `[profile.release-cli]`: inherits `release`, plus `panic = "abort"` and `strip = true`
- Build with `RUSTFLAGS="-C target-cpu=native"` to unlock AVX2 / AVX-512 / NEON on the host CPU.
- Set `CARGO_TARGET_DIR` outside the source tree (e.g. `local/rust-target`) so `rust/` stays clean.

```sh
export CARGO_TARGET_DIR="$PWD/local/rust-target"
export RUSTFLAGS="-C target-cpu=native"

# Standalone stripped CLI (3.88 MB)
cargo build --manifest-path rust/Cargo.toml --profile release-cli -p privacy-engine-cli

# Optional PyO3 accelerator module
PYO3_PYTHON="$(which python3)" \
  cargo build --manifest-path rust/Cargo.toml --release -p privacy-engine-py

# Tests
cargo test --manifest-path rust/Cargo.toml --workspace --release
```

## Profile-Guided Optimizations (Measured with Criterion)

Measured on `INTEL(R) XEON(R) PLATINUM 8581C CPU @ 2.10GHz` (4 vCPUs, AVX-512):

```sh
CARGO_TARGET_DIR="$PWD/local/rust-target" RUSTFLAGS="-C target-cpu=native" \
  cargo bench --manifest-path rust/Cargo.toml -p privacy-engine-core --bench core_bench -- \
  --warm-up-time 1 --measurement-time 2
```

| Benchmark | Before / Baseline | After / Optimized | Speedup / Notes |
|---|---:|---:|---|
| `normalize` (`SAMPLE_ASCII` vs Unicode NFKC) | `3.79 µs` (NFKC) | `120.14 ns` (ASCII fast-path) | **31.6×** zero-alloc borrow |
| `rules_hp` (PII sample: `RegexSet` vs direct `Regex`) | `215.94 µs` (`RegexSet`) | `8.04 µs` (direct) | **26.9×** faster |
| `rules_hp` (clean sample: `RegexSet` vs direct `Regex`) | `91.31 µs` (`RegexSet`) | `4.22 µs` (direct) | **21.6×** faster |
| `features_encode` (fresh alloc vs reused `FeatureScratch`) | `5.98 µs` | `5.15 µs` | **1.16×**, zero per-doc allocs |
| `decode_interpret_64_tokens` (`onnx-17`, 69 heads) | — | `29.06 µs` | 24-byte `CompactFinding` |
| `decode_bio_64_tokens_71_labels` (BIO-71) | — | `19.50 µs` | 24-byte `CompactFinding` |

Key real profiling finding: combining all `high_precision` cue patterns into a
single `RegexSet` prefilter was **21.6–26.9× slower** than iterating individual
`Regex` objects directly (Rust's `regex` crate already runs SIMD literal
prefilters per pattern without the multi-pattern cue alternation overhead).
Removing `RegexSet` cut `rust-cli-rules` Panel A p50 from `1.085 ms` → `0.116 ms`,
Panel C p50 from `0.201 ms` → `0.008 ms`, raised 4-core `rayon` rules throughput
from `2,608` → `14,112 docs/sec`, and cut `rust-cli-nano-v2-i8` Panel A p50 from
`3.396 ms` → `2.513 ms`.

## Standalone CLI Usage (`privacy-engine-rs`)

The CLI links ONNX Runtime dynamically via `ORT_DYLIB_PATH` (reusing an existing
`libonnxruntime.so` without bundling a ~30 MB C++ runtime in git).

```sh
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so

# One-shot stdin redaction (rules-only high_precision DFA subset)
printf '%s\n' 'Email alice@example.invalid, card 4111-1111-1111-1111.' \
  | local/rust-target/release-cli/privacy-engine-rs --mode rules

# One-shot stdin redaction with verified ONNX checkpoint (SHA-256 checked on load)
printf '%s\n' 'Contact Alice Tan at alice@example.invalid.' \
  | local/rust-target/release-cli/privacy-engine-rs --mode onnx --model local/models/base-electra-i8

# Benchmark a JSONL panel with 4 lock-free ONNX Runtime sessions under rayon
local/rust-target/release-cli/privacy-engine-rs \
  --mode onnx --model local/models/nano-v2-i8 \
  --threads 1 --sessions 4 --batch-threads 4 \
  --bench-panel local/eval/panels/panel_a_indist.jsonl
```

Notes:
- `--mode rules` runs the linear-time `high_precision` DFA subset (not Python's
  `rule_mode="full"` prose heuristics), giving `100%` clean preservation at
  `0.008 ms` p50 on Panel C (`14,112 docs/sec` on 4 cores on Panel A).
- `--mode onnx` verifies `detector.onnx` (and `tokenizer.json` for
  `onnx-transformer-v1`) SHA-256 digests and fails closed (`ModelUnavailable`)
  on missing/tampered files or symlinked artifacts.

## Optional PyO3 Accelerator (`_privacy_engine_rs`)

When `_privacy_engine_rs.so` is present on `PYTHONPATH` / `site-packages`,
`privacy_engine._accel.get_rust()` automatically routes `features.py`,
`native.py`, `decode.py`, and `transformer.py` through Rust's zero-boxing
byte-buffer functions (`encode_features_bytes`, `interpret_logits_bytes`,
`decode_bio_logits_bytes`), verified bit-exact against pure Python by
`tests/test_rust_parity.py`.

Set `PRIVACY_ENGINE_NO_RUST=1` to force pure-Python execution for A/B checks or
debugging.
