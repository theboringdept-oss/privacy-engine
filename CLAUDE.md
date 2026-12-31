# CLAUDE.md

Read [AGENTS.md](AGENTS.md) first for the complete architecture map, security invariants, pinned model registry, and verification workflow.

## Quick Reference

- **Package root:** `src/privacy_engine/` (Apache-2.0, Python 3.11+, zero required core dependencies)
- **Optional Rust workspace:** `rust/crates/{privacy-engine-core,privacy-engine-cli,privacy-engine-server,privacy-engine-py}/`
- **Default ONNX model shortcut:** `base` (`16.9M`, `TheBoringDept/privacy-engine-base`, verified via `src/privacy_engine/hub.py`)
- **Other shortcuts:** `mini` (`13.5M`, `14.3 MB`), `pro` (`32.1M`, `102.2 MB`), `nano` (`3.5M`, `4.2 MB`); legacy names work via `MODEL_ALIASES`
- **Adoption recipes:** [docs/USE_CASES.md](docs/USE_CASES.md)
- **Tests (Python):** `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -q`
- **Tests (Rust):** `CARGO_TARGET_DIR="/tmp/privacy-engine-target" cargo test --manifest-path rust/Cargo.toml --workspace --release`
- **Sidecar session cleanup:** `DELETE /v1/sessions/{session_id}` + `--session-ttl-secs` (default `900s`, `0` disables)

## Core Rules

1. Fail closed (`ModelUnavailable` on missing/tampered models; block send on residual PII).
2. Keep core Python stdlib-only and offline during scanning.
3. Never log raw user text, `scope["state"]["privacy"]`, vault contents, or credentials.
4. Keep Python and Rust rules/normalizers/decoders in parity (`tests/test_rust_parity.py`).
5. Never claim 100% recall, regulatory compliance certification, or formal differential privacy guarantees.
