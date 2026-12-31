# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Zero-API-key wire-level leak demo: `python -m privacy_engine verify` (`src/privacy_engine/verify.py`) testing planted values across chat content, JSON `tool_calls` arguments, and tool outputs against a loopback `127.0.0.1` mock upstream (plus reversible reply restoration checks).
- Plain-English **Coverage & Known-Limits Register** ([`docs/COVERAGE_AND_LIMITS.md`](docs/COVERAGE_AND_LIMITS.md)) cataloging all 35 sensitive categories, detector tier trade-offs, opt-in regional packs (`us`, `uk`, `eu`, `sg`), covered vs. automatic pass-through surfaces, and honest non-claims.
- Strictly out-of-distribution `OOD (B/D/E/F)` column and explicit OpenAI Privacy Filter no-`organisation` schema fairness note in `README.md` and `benchmarks/RESULTS.md`.
- Open-source governance and contributor standards: `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CHANGELOG.md`, `.editorconfig`, `.github/CODEOWNERS`, `.github/dependabot.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, and YAML Issue Forms under `.github/ISSUE_TEMPLATE/`.
- Supply-chain-hardened GitHub Actions CI (`.github/workflows/ci.yml`): least-privilege `contents: read` permissions, concurrency cancellation, SHA-pinned third-party actions, pure-Python parity run (`PRIVACY_ENGINE_NO_RUST=1`), `py_compile` check, and a dedicated `security-and-hygiene` job checking for binary weights, `hub.py` SHA-256 / HTTPS invariants, JSON validity, Markdown links/anchors/tables, leaked secret patterns, and private references.

### Fixed
- `LLMGuard(model=..., threads=...)` now forwards `model` and `threads` directly to `PrivacyEngine` (and rejects passing both `engine` and `model`/`threads`).
- Fixed `docs/USE_CASES.md` agent recipe example (`safe_payload.value` → `safe_payload.require()`).

### Changed
- Flipped `TheBoringDept/privacy-engine-{nano,mini,base,pro}`, `TheBoringDept/privacy-engine-eval-v0.3`, and the HF Collection public (zero token required) and updated docs accordingly.
- Added `Changelog` and `Issues` URLs to `pyproject.toml`.

## [0.3.0a1] - 2026-12-31

### Added
- **Standardized Option A ONNX INT8 model tiers** pinned by commit SHA and SHA-256 in `src/privacy_engine/hub.py` (`TheBoringDept` Hugging Face Collection):
  - `base` (`16.9M`, `59.6 MB`, recommended default)
  - `mini` (`13.5M`, `14.3 MB`, tiny footprint)
  - `pro` (`32.1M`, `102.2 MB`, max recall & lowest Panel H FP char rate)
  - `nano` (`3.5M`, `4.2 MB`, custom dilated CNN firehose)
  - Backwards-compatible `MODEL_ALIASES` and `resolve_model_name()` for former pre-release names (`base-ettin-17m-v3-i8`, `base-electra-v3-i8`, `base-ettin-32m-v2-i8`, `nano-v4-i8`) and full slugs.
- **Adoption & documentation suite:** `docs/USE_CASES.md` (6 copy-paste recipes + PDF/OCR/audio guide), `docs/HOW_IT_WORKS.md`, `docs/DATASETS_AND_PROVENANCE.md`, placement checklist (`Where to place the engine`), `AGENTS.md`, `CLAUDE.md`, `llms.txt`, and 6 plain-English SVG diagrams.
- **19-system, 8-panel English CPU benchmark (`2,585` docs, `9,677` gold spans):** integrated Apple M3 Max 7-system external results (`benchmarks/m3max_external_8panel.json`) covering OpenAI Privacy Filter, NVIDIA GLiNER-PII, Fastino GLiNER2, Agnost PII, Rizzo-PII 0.3B, DataAnonymiser DARE (`CC BY-NC 4.0`), and LLMFusion GLiNER sidecar alongside Linux Xeon runs.
- **Rust workspace (`rust/`):** full-parity core (`privacy-engine-core`), stripped CLI (`privacy-engine-rs`) with tuned 3-stage `replace`/`union` cascade, `axum` HTTP sidecar (`privacy-engine-server`) with idle session TTL expiry (`--session-ttl-secs`, default `900s`) and `DELETE /v1/sessions/{session_id}`, and zero-boxing PyO3 accelerator (`privacy-engine-py`).
- **Layer 2 disclosure budgets (`privacy_engine.disclosure`):** crash-safe SQLite WAL journal and `ActionBudgetGate` for cross-session shared-audience limits.
- **Zero-dependency Python core:** Python 3.11+ stdlib-only core package with fail-closed `hub.py` downloader, `LLMGuard` / `AsyncLLMGuard`, streaming placeholder restorer, `PrivacyASGIMiddleware`, and opt-in regional packs (`us`, `uk`, `eu`, `sg`).
