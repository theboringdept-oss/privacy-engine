# Working in Privacy Engine

Guide for coding agents and contributors working in the `privacy-engine` open-source repository.

## Overview

`privacy-engine` is a CPU-first, fail-closed local privacy filter for AI / LLM applications (`Apache-2.0`, Python 3.11+, zero required core dependencies). It masks detected sensitive data locally before outbound calls, restores placeholders safely on streaming replies, and optionally enforces cross-call disclosure budgets via SQLite. Optional native Rust crates (`rust/`) provide a standalone CLI (`privacy-engine-rs`), HTTP sidecar (`privacy-engine-server`), and PyO3 accelerator (`_privacy_engine_rs`).

## Architecture & Module Map

| Concern | Implementation | Primary Tests |
|---|---|---|
| Public API, facade & batching | `src/privacy_engine/engine.py`, `__init__.py`, `__main__.py`, `async_api.py`, `types.py` | `tests/test_engine.py`, `tests/test_cli.py`, `tests/test_production.py` |
| Normalization & deterministic rules | `src/privacy_engine/normalize.py`, `recognise.py`, `names.py`, `taxonomy.py`, `regional/` | `tests/test_normalize.py`, `tests/test_recognise.py` |
| Policies, session vault & restoration | `src/privacy_engine/policy.py`, `session.py`, `bridge.py` | `tests/test_engine.py` |
| LLM chat, streaming restore & ASGI middleware | `src/privacy_engine/llm/`, `middleware.py` | `tests/test_llm.py`, `tests/test_production.py` |
| Verified model registry & SHA-256 downloader | `src/privacy_engine/hub.py` | `tests/test_production.py` |
| Native ONNX & pluggable detectors | `src/privacy_engine/detectors/` (`native.py`, `transformer.py`, `decode.py`, `features.py`, `heads.py`, `adapters.py`) | `tests/test_detectors.py`, `tests/test_rust_parity.py` |
| Layer 2 disclosure budgets & host gateway | `src/privacy_engine/disclosure/` (`authority.py`, `contracts.py`, `evidence.py`, `gateway.py`, `journal.py`, `transport.py`, `host/`) | `tests/test_disclosure.py`, `tests/test_host.py` |
| Optional Rust accelerator dispatch | `src/privacy_engine/_accel.py` | `tests/test_rust_parity.py` |
| Native Rust core, CLI, sidecar & PyO3 | `rust/crates/{privacy-engine-core,privacy-engine-cli,privacy-engine-server,privacy-engine-py}/` | `cargo test --workspace --release` |
| Training, QAT quantization & ONNX export | `training/` (`data.py`, `fetch_clean_prose.py`, `model.py`, `train_nano.py`, `train_transformer.py`, `export.py`) | `python3 -m py_compile training/*.py` |
| Benchmarks & SVG asset generator | `benchmarks/` (`eval_suite.py`, `pending_competitors.json`, `generate_charts.py`, `RESULTS.md`, `dataset_manifest.json`) | `docs/DATASETS_AND_PROVENANCE.md` |

## Non-Negotiable Security & Design Invariants

1. **Fail closed on errors and uncertainty.** Never silently fall back to rules or raw text when a requested ONNX model is missing, symlinked, tampered, or fails SHA-256 verification. Raise `ModelUnavailable` or block outbound send.
2. **Zero required core Python dependencies.** Core rule-based scanning, `hub.py`, `middleware.py`, and SQLite disclosure ledgers must run on Python 3.11+ stdlib only. Keep `onnxruntime`, `tokenizers`, `torch`, `transformers`, `gliner`, `presidio`, and `pyyaml` strictly optional extras.
3. **Zero runtime telemetry or network calls during scanning.** Only explicit model resolution via `hub.py` may fetch pinned HTTPS artifacts when `PRIVACY_ENGINE_OFFLINE` is unset and `local_files_only=False`.
4. **Never log, persist, or echo raw user text or session state.** Do not print user inputs, `scope["state"]["privacy"]`, vault contents, or tokens (`HF_TOKEN`).
5. **Preserve offset integrity & random session placeholders.** Normalization tracks original Unicode code-point offsets accurately. Reversible placeholders stay scoped to a RAM-only session vault (cleared on `session.close()`, middleware request completion, `DELETE /v1/sessions/{session_id}`, or idle TTL expiry in `privacy-engine-server`).
6. **Keep Python and Rust behavior aligned.** When changing normalizers, rule guards, regional packs, or logit decoders, update both `src/privacy_engine/` and `rust/crates/privacy-engine-core/` and verify `tests/test_rust_parity.py`.
7. **Honest claims & clean benchmarks.** Never claim 100% PII recall, regulatory certification (GDPR/HIPAA/SOC 2/PDPA), or differential-privacy guarantees. Never mix separate evaluation splits or tune thresholds on held-out panels.
8. **Keep the source tree clean.** Put Rust build output outside the repo tree via `CARGO_TARGET_DIR` (never leave `rust/target/` or `__pycache__` behind).

## Pinned ONNX INT8 Models (`hub.py`)

| Shortcut (`model=...`) | Params | Hugging Face Repo | Role |
|---|---:|---|---|
| `base` *(default)* | `16.9M` | `TheBoringDept/privacy-engine-base` | Default balance (`59.6 MB`, MIT + Apache-2.0) |
| `mini` | `13.5M` | `TheBoringDept/privacy-engine-mini` | Tiny footprint (`14.3 MB`, Apache-2.0) |
| `pro` | `32.1M` | `TheBoringDept/privacy-engine-pro` | Max recall (`102.2 MB`, MIT + Apache-2.0) |
| `nano` | `3.5M` | `TheBoringDept/privacy-engine-nano` | High-throughput CNN (`4.2 MB`, Apache-2.0) |

All 4 repos are hosted publicly under `TheBoringDept` on Hugging Face (zero token needed; SHA-256 hashes verified automatically by `hub.py`). Legacy names resolve automatically via `MODEL_ALIASES`.

## Verification Commands

```sh
# 1. Zero-dependency Python test suite
PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -m unittest discover -s tests -q

# 2. Pure-Python parity mode (bypass optional PyO3 accelerator)
PRIVACY_ENGINE_NO_RUST=1 PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -m unittest discover -s tests -q

# 3. Editable install sanity check
python3 -m pip install --no-build-isolation --no-deps -e .

# 4. Run all runnable examples (offline, synthetic data)
for f in examples/*.py; do
  PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 python3 -B "$f" >/dev/null
done

# 5. Rust workspace release tests (build artifacts outside source tree)
CARGO_TARGET_DIR="/tmp/privacy-engine-target" \
  cargo test --manifest-path rust/Cargo.toml --workspace --release

# 6. Whitespace check
git diff --check
```

## Key Docs

- [README.md](README.md) — quickstart, benchmarks, placement rules (`Where to place the engine`)
- [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) — plain-English architecture and component walkthrough
- [docs/COVERAGE_AND_LIMITS.md](docs/COVERAGE_AND_LIMITS.md) — 35-category taxonomy, tier matrix, regional packs & known limits
- [docs/USE_CASES.md](docs/USE_CASES.md) — role recommendations and copy-paste adoption recipes (`python3 -m privacy_engine verify`)
- [docs/DATASETS_AND_PROVENANCE.md](docs/DATASETS_AND_PROVENANCE.md) — dataset licenses, SHAs, and anti-leakage checks
- [benchmarks/RESULTS.md](benchmarks/RESULTS.md) — full 8-panel tables (19 live systems), competitor catalog & M3 Max external run
- [rust/README.md](rust/README.md) — Rust core, CLI, HTTP sidecar endpoints (`DELETE /v1/sessions/{session_id}`), and Docker
- [DESIGN_PRINCIPLES.md](DESIGN_PRINCIPLES.md) — empirical design lessons
- [CONTRIBUTING.md](CONTRIBUTING.md) — contributor workflow, invariants, and Apache-2.0 terms
- [SECURITY.md](SECURITY.md) — private vulnerability reporting and security scope
- [CHANGELOG.md](CHANGELOG.md) — release history and notable changes
- `.github/` — `CODEOWNERS`, `dependabot.yml`, PR template, YAML Issue Forms, and SHA-pinned CI workflow
- [llms.txt](llms.txt) — compact LLM discovery index
