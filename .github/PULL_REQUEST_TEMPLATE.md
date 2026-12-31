## Summary

<!-- Describe what this PR changes and why in 1–3 sentences. -->

## Related Issue

<!-- Link an issue if applicable (for example: Fixes #123). -->

## Type of Change

- [ ] Bug fix (non-breaking)
- [ ] New feature (non-breaking)
- [ ] Documentation / benchmark update
- [ ] Refactor / performance improvement
- [ ] Breaking change (explain migration below)

## Testing Performed

<!-- List commands run and results (for example: unittest, PRIVACY_ENGINE_NO_RUST=1, examples, cargo test). -->

- [ ] `PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -q`
- [ ] `for ex in examples/*.py; do PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 python3 -B "$ex" >/dev/null; done`
- [ ] `CARGO_TARGET_DIR="/tmp/privacy-engine-target" cargo test --manifest-path rust/Cargo.toml -p privacy-engine-core --features sqlite,onnx` *(if Rust code changed)*

## Security & Invariant Checklist

- [ ] Fail-closed behavior preserved (no silent fallback to rules or raw text on model/load errors)
- [ ] Zero required core Python dependencies added (`pyproject.toml` `dependencies = []`)
- [ ] Zero real PII, customer text, or live secrets included in code, tests, docs, or PR description
- [ ] No binary model weights or archives committed (`.onnx`, `.pt`, `.safetensors`, `.whl`, `.so`, `.tar.gz`, `.zip`)
- [ ] Python and Rust parity maintained *(if normalizers, rules, regional packs, or decoders changed)*
- [ ] No unverified claims of 100% recall, regulatory certification, or differential-privacy guarantees
