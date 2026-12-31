#!/usr/bin/env bash
set -euo pipefail

# Build reproducible native Rust release artifacts (CLI, HTTP sidecar, PyO3 extension)
# and emit SHA-256 checksums without polluting oss/rust/ with target directories.
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/local/dist-rust}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$REPO_ROOT/local/rust-target}"
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"

mkdir -p "$OUT_DIR"
cargo build --manifest-path "$REPO_ROOT/oss/rust/Cargo.toml" --profile release-cli \
  -p privacy-engine-cli -p privacy-engine-server
cargo build --manifest-path "$REPO_ROOT/oss/rust/Cargo.toml" --release \
  -p privacy-engine-py

cp "$CARGO_TARGET_DIR/release-cli/privacy-engine-rs" "$OUT_DIR/"
cp "$CARGO_TARGET_DIR/release-cli/privacy-engine-server" "$OUT_DIR/"
cp "$CARGO_TARGET_DIR/release/lib_privacy_engine_rs.so" "$OUT_DIR/_privacy_engine_rs.so"

(
  cd "$OUT_DIR"
  sha256sum privacy-engine-rs privacy-engine-server _privacy_engine_rs.so > SHA256SUMS.txt
)
cat "$OUT_DIR/SHA256SUMS.txt"
