# Contributing to Privacy Engine

Thank you for helping make local, CPU-first privacy filtering safer and easier to use.

## How to Contribute

1. **Discuss large changes first:** Open a GitHub Discussion or Feature Request before starting big architectural changes.
2. **Fork and branch:** Fork `theboringdept-oss/privacy-engine` and create a focused branch off `main`.
3. **Keep PRs small and single-purpose:** One fix or feature per pull request makes review fast and safe.
4. **Open a Pull Request:** Fill out the PR template checklist. We use **squash merges** onto `main` to keep history clean.

All changes to `main` require passing CI checks (`python-tests (3.11)`, `python-tests (3.12)`, `rust-core-tests`, and `security-and-hygiene`) and maintainer review.

## Local Development & Verification

```sh
# 1. Editable install (zero required core Python dependencies)
pip install -e .

# 2. Core Python unit tests (stdlib only)
PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -m unittest discover -s tests -q

# 3. Pure-Python parity mode (bypasses optional PyO3 accelerator)
PRIVACY_ENGINE_NO_RUST=1 PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 \
  python3 -B -m unittest discover -s tests -q

# 4. Run all offline examples
for ex in examples/*.py; do
  PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 python3 -B "$ex" >/dev/null
done

# 5. Syntax-check training & benchmark scripts
PYTHONDONTWRITEBYTECODE=1 python3 -B -m py_compile training/*.py benchmarks/*.py

# 6. Rust workspace tests (keep build output outside the source tree)
CARGO_TARGET_DIR="/tmp/privacy-engine-target" \
  cargo test --manifest-path rust/Cargo.toml -p privacy-engine-core --features sqlite,onnx
CARGO_TARGET_DIR="/tmp/privacy-engine-target" \
  cargo test --manifest-path rust/Cargo.toml -p privacy-engine-server
```

Optional extras for local testing: `pip install -e ".[onnx]"` (local ONNX INT8 models), `.[yaml]`, `.[hf]`, `.[gliner]`, `.[presidio]`, `.[train]`.

## Non-Negotiable Project Invariants

1. **Fail closed:** Missing, symlinked, tampered, or unverified models must raise `ModelUnavailable` — never silently fall back to rules or pass raw text through.
2. **Zero required core Python dependencies:** Core scanning, `hub.py`, `middleware.py`, and SQLite disclosure ledgers must stay Python 3.11+ stdlib-only.
3. **Zero scanning telemetry or network calls:** Only explicit model downloads in `hub.py` may touch the network (and never when `PRIVACY_ENGINE_OFFLINE=1`).
4. **Python and Rust parity:** If you change normalizers, rule guards, regional packs, or logit decoders, update both `src/privacy_engine/` and `rust/crates/privacy-engine-core/` and verify `tests/test_rust_parity.py`.
5. **No real PII or secrets anywhere:** Use only invented/synthetic data in tests, examples, issues, and PRs.
6. **No binary model weights in Git:** Do not commit `.onnx`, `.pt`, `.pth`, `.bin`, `.safetensors`, `.npz`, `.whl`, `.so`, `.tar.gz`, or `.zip` files. Model weights live on Hugging Face (pinned by SHA-256 in `src/privacy_engine/hub.py`).
7. **Honest claims & clean benchmarks:** Never claim 100% recall, regulatory certification (GDPR/HIPAA/SOC 2/PDPA), or differential-privacy guarantees. Never tune thresholds on held-out evaluation panels.

## Reporting Security Issues

Please do **not** report vulnerabilities in public Issues or PRs. Follow [SECURITY.md](SECURITY.md) instead.

## Licensing

By submitting a contribution to this repository, you agree that it is licensed under the **[Apache License 2.0](LICENSE)** (Section 5 — standard *inbound = outbound* licensing). No separate CLA is required.

Please also follow our [Code of Conduct](CODE_OF_CONDUCT.md).
