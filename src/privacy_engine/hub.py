"""Verified local model registry and optional SHA-256-checked HTTPS downloader.

Pure Python standard library (zero required third-party dependencies).
Models are never downloaded without explicit verification hashes, and offline
mode (``local_files_only=True`` or ``PRIVACY_ENGINE_OFFLINE=1``) always fails
closed with ``ModelUnavailable``.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .detectors.native import ModelUnavailable

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Declarative registry entry for an officially supported native ONNX model."""

    name: str
    format: str
    parameters: int
    license: str
    files: tuple[str, ...]
    description: str
    base_url: str | None = None
    manifest_sha256: str | None = None
    file_sha256: tuple[tuple[str, str], ...] = ()
    training_sources: tuple[str, ...] = ()
    notes: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "nano-v2-i8": ModelSpec(
        name="nano-v2-i8",
        format="onnx-17",
        parameters=3_459_461,
        license="Apache-2.0 (code) / CC BY 4.0 data attribution",
        files=("model.json", "detector.onnx"),
        description="Tier 1 ultra-fast dilated (1,2,4,1) Tagger INT8 (~4.2 MB, ~5.4 ms CPU p50).",
        training_sources=(
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
        ),
        notes="Train locally via `python -m training.train_nano` or set base_url + pins on release.",
    ),
    "base-electra-i8": ModelSpec(
        name="base-electra-i8",
        format="onnx-transformer-v1",
        parameters=13_501_255,
        license="Apache-2.0 (encoder + code) / CC BY 4.0 data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 uncased ELECTRA-small BIO-71 INT8 (~15 MB, ~18 ms CPU p50, 99.5% clean).",
        training_sources=(
            "google/electra-small-discriminator@refs/pr/2",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
        ),
        notes="Train locally via `python -m training.train_transformer` or set base_url + pins on release.",
    ),
    "base-ettin-17m-i8": ModelSpec(
        name="base-ettin-17m-i8",
        format="onnx-transformer-v1",
        parameters=16_881_479,
        license="MIT (encoder) / Apache-2.0 (code) / CC BY 4.0 data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 cased ModernBERT (Ettin-17M) BIO-71 INT8 tuned for organisations + global English.",
        training_sources=(
            "jhu-clsp/ettin-encoder-17m@refs/pr/5",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
        ),
        notes="Train locally via `python -m training.train_transformer --model-id jhu-clsp/ettin-encoder-17m --revision refs/pr/5`.",
    ),
    "nano-v3-i8": ModelSpec(
        name="nano-v3-i8",
        format="onnx-17",
        parameters=3_459_461,
        license="Apache-2.0 (code) / CC BY 4.0 + MIT + Apache-2.0 data attribution",
        files=("model.json", "detector.onnx"),
        description="Tier 1 Phase 5 multi-domain dilated (1,2,4,1) Tagger INT8 (4.24 MB, 96.1% A, 85.9% B, 4.3 ms Py / 2.0 ms Rust).",
        manifest_sha256="f4dd991a70e2ca9239cd2e8b845635cafbf0af5ba9b0d24b71472f133faee4c2",
        file_sha256=(
            ("detector.onnx", "771f368b39cfe8365eade150098199d3a6d51ab5d49bb434a0de9d3dc1acaf7a"),
        ),
        training_sources=(
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
        ),
        notes="Local release pins populated; set base_url to immutable Hugging Face commit SHA URL on publish.",
    ),
    "base-electra-v2-i8": ModelSpec(
        name="base-electra-v2-i8",
        format="onnx-transformer-v1",
        parameters=13_501_255,
        license="Apache-2.0 (encoder + code) / permissive data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Phase 5 multi-domain uncased ELECTRA-small BIO-71 INT8 (14.29 MB MatMul+Gather, 0.9625 5-panel macro PII, 18.3 ms Py A).",
        manifest_sha256="1526e7446c79fdd628e3498c901700bfa3f2d01ac4b1351a909ef65dd06e3f81",
        file_sha256=(
            ("detector.onnx", "a58ad392ec310fa68874eb603c96012700b0693a588af00a522761bc25b6a168"),
            ("tokenizer.json", "8b79639ec74b46604e730f505186eaafb1006d2fd00f2c4930d168bb7f894680"),
        ),
        training_sources=(
            "google/electra-small-discriminator@refs/pr/2",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
        ),
        notes="Local release pins populated; set base_url to immutable Hugging Face commit SHA URL on publish.",
    ),
    "base-ettin-17m-v2-i8": ModelSpec(
        name="base-ettin-17m-v2-i8",
        format="onnx-transformer-v1",
        parameters=16_881_479,
        license="MIT (encoder) / Apache-2.0 (code) / permissive data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Phase 5 QAT + selective dynamic INT8 cased ModernBERT Ettin-17M (59.58 MB, 0.9657 5-panel macro PII, 12.5 ms Py A).",
        manifest_sha256="59a223619b0a37403f83cd29ff4cc1093a078fb07b5f2915528488d2729b9d7c",
        file_sha256=(
            ("detector.onnx", "f16f2185dc44378d7ed98d5435efdc7c2cd510029c19b7365d0cdf54be03f29f"),
            ("tokenizer.json", "e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1"),
        ),
        training_sources=(
            "jhu-clsp/ettin-encoder-17m@refs/pr/5",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
        ),
        notes="Local release pins populated; set base_url to immutable Hugging Face commit SHA URL on publish.",
    ),
    "base-ettin-17m-v2-fp32": ModelSpec(
        name="base-ettin-17m-v2-fp32",
        format="onnx-transformer-v1",
        parameters=16_881_479,
        license="MIT (encoder) / Apache-2.0 (code) / permissive data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Phase 5 FP32 cased ModernBERT Ettin-17M (67.70 MB, 0.9509 5-panel macro PII, 0.990 C clean, 0.579 G clean).",
        manifest_sha256="f3c78fa6759b55646bb9541f796f33f8d295d4c63f755a9e4aeb9830330b50a7",
        file_sha256=(
            ("detector.onnx", "e5efc6fe590354fe5bbb5c9ec5aeea3c5aaeda1428e7a97af9b82e70b80bf6f4"),
            ("tokenizer.json", "e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1"),
        ),
        training_sources=(
            "jhu-clsp/ettin-encoder-17m@refs/pr/5",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
        ),
        notes="Pre-QAT FP32 reference; set base_url to immutable Hugging Face commit SHA URL on publish.",
    ),
    "base-ettin-32m-i8": ModelSpec(
        name="base-ettin-32m-i8",
        format="onnx-transformer-v1",
        parameters=32_058_311,
        license="MIT (encoder) / Apache-2.0 (code) / permissive data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Phase 5 QAT + selective dynamic INT8 cased ModernBERT Ettin-32M (102.18 MB, #1 0.9888 macro critical, 0.9647 macro PII, 0.558 G clean).",
        manifest_sha256="61e9b3d7b58d9750a3aa8f26906751ddfffe97806bb1b3a22de7d0c916ec0976",
        file_sha256=(
            ("detector.onnx", "de3030e5b552a6e95987194c7293a4f86d752f0e2e74c4d275116481f0cdec4e"),
            ("tokenizer.json", "e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1"),
        ),
        training_sources=(
            "jhu-clsp/ettin-encoder-32m@refs/pr/3",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
        ),
        notes="Local release pins populated; set base_url to immutable Hugging Face commit SHA URL on publish.",
    ),
    "base-ettin-32m-fp32": ModelSpec(
        name="base-ettin-32m-fp32",
        format="onnx-transformer-v1",
        parameters=32_058_311,
        license="MIT (encoder) / Apache-2.0 (code) / permissive data attribution",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Phase 5 FP32 cased ModernBERT Ettin-32M (128.48 MB, 0.9581 macro PII, 0.990 C clean, 0.579 G clean).",
        manifest_sha256="63feb7317a008eb6cf85289524ed68dac5c107d81c9780c7a970499dd3560774",
        file_sha256=(
            ("detector.onnx", "077a8e46ff4b164c438b759427eafc4184b09b114e010d256bc58dbedf489a1c"),
            ("tokenizer.json", "e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1"),
        ),
        training_sources=(
            "jhu-clsp/ettin-encoder-32m@refs/pr/3",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
        ),
        notes="Pre-QAT FP32 reference; set base_url to immutable Hugging Face commit SHA URL on publish.",
    ),
    "nano": ModelSpec(
        name="nano",
        format="onnx-17",
        parameters=3_459_461,
        license="Apache-2.0",
        files=("model.json", "detector.onnx"),
        description="Tier 1 Firehose Speed custom dilated CNN INT8 (3.5M params, 4.24 MB, 2.16 ms Rust CLI, 1,078 docs/s 4-core, 0.883 H clean). Former name: nano-v4-i8.",
        base_url="https://huggingface.co/TheBoringDept/privacy-engine-nano/resolve/1a1022b57a4eca38a02868fe93ee69d9bed2cf58",
        manifest_sha256="a7bc1dce30244c026444ce577fe5d178f8476ee451bfc171883437c1fa9fa18e",
        file_sha256=(
            ("detector.onnx", "1a84d94f44c94f9fe50b1a59e2e3a746f784e7603a4e3ac65b10901e4f05e116"),
        ),
        training_sources=(
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
            "real zero-PII prose (IETF RFCs, Rust Book, FastAPI, NumPy, Python stdlib, cosmopedia-100k) + hard operational negatives",
        ),
        notes="Public release in TheBoringDept org on Hugging Face; SHA-256 verified automatically.",
    ),
    "mini": ModelSpec(
        name="mini",
        format="onnx-transformer-v1",
        parameters=13_501_255,
        license="Apache-2.0",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Tiny Footprint uncased ELECTRA-small INT8 (13.5M params, 14.29 MB, 132 MB Rust RSS, 1.000 C, 0.821 G, 0.973 H clean). Former name: base-electra-v3-i8.",
        base_url="https://huggingface.co/TheBoringDept/privacy-engine-mini/resolve/c19b7b07e7080e684bca95d180d3de99a3b0e640",
        manifest_sha256="2762b3466d4906a78ea159079d961c819c2eba0a2b7815f4d3c861f6e7661b2b",
        file_sha256=(
            ("detector.onnx", "53ddc30cb477e968e32128ec675093ee17110efd1eace5b330b34b11a2a4755e"),
            ("tokenizer.json", "8b79639ec74b46604e730f505186eaafb1006d2fd00f2c4930d168bb7f894680"),
        ),
        training_sources=(
            "google/electra-small-discriminator@refs/pr/2",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
            "real zero-PII prose (IETF RFCs, Rust Book, FastAPI, NumPy, Python stdlib, cosmopedia-100k) + hard operational negatives",
        ),
        notes="Public release in TheBoringDept org on Hugging Face; SHA-256 verified automatically.",
    ),
    "base": ModelSpec(
        name="base",
        format="onnx-transformer-v1",
        parameters=16_881_479,
        license="MIT (encoder) / Apache-2.0 (code)",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Recommended Default cased ModernBERT Ettin-17M QAT selective INT8 (16.9M params, 59.58 MB, 9.07 ms Rust, 0.9938 Py mCrit, 1.000 C, 0.810 G, 0.960 H). Former name: base-ettin-17m-v3-i8.",
        base_url="https://huggingface.co/TheBoringDept/privacy-engine-base/resolve/0d874082804c8efa8c84170488c765905ac0de85",
        manifest_sha256="4d4850654ae446badef4e859388f99ea5f1a9d0d652c6fafcdebf72543ba7343",
        file_sha256=(
            ("detector.onnx", "75da7eaeae67e49b55e3fbf31ce687d724aafc928742aeda58e0cee57fea7604"),
            ("tokenizer.json", "e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1"),
        ),
        training_sources=(
            "jhu-clsp/ettin-encoder-17m@refs/pr/5",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
            "real zero-PII prose (IETF RFCs, Rust Book, FastAPI, NumPy, Python stdlib, cosmopedia-100k) + hard operational negatives",
        ),
        notes="Public release in TheBoringDept org on Hugging Face; SHA-256 verified automatically.",
    ),
    "pro": ModelSpec(
        name="pro",
        format="onnx-transformer-v1",
        parameters=32_058_311,
        license="MIT (encoder) / Apache-2.0 (code)",
        files=("model.json", "detector.onnx", "tokenizer.json"),
        description="Tier 2 Max Safety & Recall cased ModernBERT Ettin-32M QAT selective INT8 (32.1M params, 102.18 MB, 0.9673 Rust mSpan, 0.9939 Py mCrit, 0.768 G, 0.967 H). Former name: base-ettin-32m-v2-i8.",
        base_url="https://huggingface.co/TheBoringDept/privacy-engine-pro/resolve/533cbeacbde79a6a9a6f4dd7e81625808ff8d9f0",
        manifest_sha256="927a5aa2638db48750b0c1348afc5fec64bc5c54a76b80fe083461f9b1e48757",
        file_sha256=(
            ("detector.onnx", "5401ef52f591ee4c261ca105efb2c57407651f0a912ad80f58996b82a2b8c0cd"),
            ("tokenizer.json", "e0a696f1fbf0f2c7d212e8b9e133250d19bd1c7e5bc34fc91c59d008894dc7b1"),
        ),
        training_sources=(
            "jhu-clsp/ettin-encoder-32m@refs/pr/3",
            "ai4privacy/pii-masking-openpii-1.5m@a785eb528e28be2693c3718a27e066970de5dadb",
            "nvidia/Nemotron-PII@b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
            "gretelai/gretel-pii-masking-en-v1",
            "gravitee-io/pii-detection-dataset (DataikuNLP/kiji-pii-training-data, urchade/synthetic-pii-ner-mistral-v1, beki/privy; gretelai finance excluded)",
            "Tamarillo/agent-pii-secrets-2026",
            "perplexity-ai/PII-TRACE",
            "real zero-PII prose (IETF RFCs, Rust Book, FastAPI, NumPy, Python stdlib, cosmopedia-100k) + hard operational negatives",
        ),
        notes="Public release in TheBoringDept org on Hugging Face; SHA-256 verified automatically.",
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "nano-v4-i8": "nano",
    "base-electra-v3-i8": "mini",
    "base-ettin-17m-v3-i8": "base",
    "base-ettin-32m-v2-i8": "pro",
    "privacy-engine-nano": "nano",
    "privacy-engine-mini": "mini",
    "privacy-engine-base": "base",
    "privacy-engine-pro": "pro",
}


def resolve_model_name(name: str) -> str:
    """Map legacy pre-release names and full slugs to canonical tier keys."""
    return MODEL_ALIASES.get(name, name)


def default_cache_dir() -> Path:
    env = os.environ.get("PRIVACY_ENGINE_CACHE_DIR")
    if env and env.strip():
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg and xdg.strip() else (Path.home() / ".cache")
    return base / "privacy-engine" / "models"


def _is_offline(local_files_only: bool) -> bool:
    if local_files_only:
        return True
    flag = os.environ.get("PRIVACY_ENGINE_OFFLINE", "").strip().lower()
    return flag in ("1", "true", "yes", "on")


def _verify_dir(directory: Path, spec: ModelSpec | None, expected_manifest_sha256: str | None) -> Path:
    manifest_path = directory / "model.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ModelUnavailable(f"Missing or symlinked model.json in {directory}")
    raw = manifest_path.read_bytes()
    actual_manifest_pin = sha256(raw).hexdigest()
    if expected_manifest_sha256 is not None:
        if not _HEX64.match(expected_manifest_sha256):
            raise ModelUnavailable("Invalid manifest_sha256 pin format")
        if actual_manifest_pin != expected_manifest_sha256:
            raise ModelUnavailable("Cached model manifest SHA-256 mismatch")
    try:
        meta = json.loads(raw.decode("utf-8"))
    except Exception:
        raise ModelUnavailable("Malformed model.json") from None
    if type(meta) is not dict:
        raise ModelUnavailable("Invalid model.json object")

    required_files = list(spec.files) if spec is not None else ["model.json", "detector.onnx"]
    if meta.get("format") == "onnx-transformer-v1" and "tokenizer.json" not in required_files:
        required_files.append("tokenizer.json")

    expected_hashes: dict[str, str] = {}
    if isinstance(meta.get("sha256"), str):
        expected_hashes["detector.onnx"] = meta["sha256"]
    if isinstance(meta.get("tokenizer_sha256"), str):
        expected_hashes["tokenizer.json"] = meta["tokenizer_sha256"]
    if spec is not None:
        for fname, digest in spec.file_sha256:
            expected_hashes[fname] = digest

    for fname in required_files:
        fpath = directory / fname
        if not fpath.is_file() or fpath.is_symlink():
            raise ModelUnavailable(f"Missing or symlinked model artifact: {fname}")
        if fname in expected_hashes:
            digest = expected_hashes[fname]
            if not _HEX64.match(digest):
                raise ModelUnavailable(f"Invalid SHA-256 pin for {fname}")
            h = sha256()
            with fpath.open("rb") as fd:
                for chunk in iter(lambda: fd.read(1 << 20), b""):
                    h.update(chunk)
            if h.hexdigest() != digest:
                raise ModelUnavailable(f"SHA-256 verification failed for {fname}")
    return directory


def _is_hf_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    host = hostname.lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")


class _HfAuthRedirectHandler(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and not _is_hf_host(urlparse(newurl).hostname):
            new_req.remove_header("Authorization")
        return new_req


def _download_file_verified(
    url: str,
    dest: Path,
    expected_sha256: str,
    *,
    allow_http_localhost: bool = False,
) -> None:
    parsed = urlparse(url)
    is_https = parsed.scheme == "https"
    is_local_http = (
        allow_http_localhost
        and parsed.scheme == "http"
        and parsed.hostname in ("127.0.0.1", "localhost", "::1")
    )
    if not (is_https or is_local_http):
        raise ModelUnavailable(f"Refusing non-HTTPS model URL: {url}")
    if not _HEX64.match(expected_sha256):
        raise ModelUnavailable("Verified downloads require a 64-hex SHA-256 pin")

    dest.parent.mkdir(parents=True, exist_ok=True)
    fd_num, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
    tmp_path = Path(tmp_name)
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    headers = {}
    if hf_token and is_https and _is_hf_host(parsed.hostname):
        headers["Authorization"] = f"Bearer {hf_token}"
    req = Request(url, headers=headers)
    opener = build_opener(_HfAuthRedirectHandler())
    try:
        total = 0
        h = sha256()
        with os.fdopen(fd_num, "wb") as out, opener.open(req, timeout=60) as resp:  # noqa: S310
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_DOWNLOAD_BYTES:
                    raise ModelUnavailable("Downloaded model artifact exceeds size limit")
                h.update(chunk)
                out.write(chunk)
        if total == 0:
            raise ModelUnavailable("Downloaded model artifact is empty")
        if h.hexdigest() != expected_sha256:
            raise ModelUnavailable(f"SHA-256 mismatch while downloading {dest.name}")
        tmp_path.replace(dest)
    except ModelUnavailable:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise ModelUnavailable(f"Failed to download verified model file: {dest.name}") from None


def download_model(
    spec: ModelSpec | str,
    *,
    cache_dir: str | Path | None = None,
    base_url: str | None = None,
    manifest_sha256: str | None = None,
    file_sha256: dict[str, str] | None = None,
    local_files_only: bool = False,
    allow_http_localhost: bool = False,
) -> Path:
    """Download and SHA-256 verify all files for a ``ModelSpec`` into the local cache."""
    if isinstance(spec, str):
        canonical = resolve_model_name(spec)
        if canonical not in MODEL_REGISTRY:
            raise ModelUnavailable(f"Unknown registered model: {spec!r}")
        resolved_spec = MODEL_REGISTRY[canonical]
    else:
        resolved_spec = spec

    if not _SAFE_NAME.match(resolved_spec.name):
        raise ModelUnavailable(f"Unsafe model name: {resolved_spec.name!r}")

    target_dir = Path(cache_dir or default_cache_dir()) / resolved_spec.name
    expected_manifest = manifest_sha256 or resolved_spec.manifest_sha256
    if (target_dir / "model.json").is_file():
        return _verify_dir(target_dir, resolved_spec, expected_manifest)

    if _is_offline(local_files_only):
        raise ModelUnavailable(
            f"Model {resolved_spec.name!r} is not cached in {target_dir} and network access is disabled."
        )

    url_root = (base_url or resolved_spec.base_url or "").rstrip("/")
    if not url_root:
        raise ModelUnavailable(
            f"No release download URL is configured yet for {resolved_spec.name!r}. "
            f"Pass a local directory path, set base_url, or train locally ({resolved_spec.notes})."
        )
    if expected_manifest is None:
        raise ModelUnavailable(
            f"Refusing to download {resolved_spec.name!r} without a pinned manifest_sha256."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    # 1. Fetch & verify model.json first to get graph/tokenizer digests.
    manifest_dest = target_dir / "model.json"
    _download_file_verified(
        f"{url_root}/model.json",
        manifest_dest,
        expected_manifest,
        allow_http_localhost=allow_http_localhost,
    )
    try:
        meta = json.loads(manifest_dest.read_bytes().decode("utf-8"))
        pins: dict[str, str] = {}
        if isinstance(meta.get("sha256"), str):
            pins["detector.onnx"] = meta["sha256"]
        if isinstance(meta.get("tokenizer_sha256"), str):
            pins["tokenizer.json"] = meta["tokenizer_sha256"]
        for fname, digest in resolved_spec.file_sha256:
            pins[fname] = digest
        if file_sha256:
            pins.update(file_sha256)

        for fname in resolved_spec.files:
            if fname == "model.json":
                continue
            if fname not in pins:
                raise ModelUnavailable(f"Missing SHA-256 pin for artifact: {fname}")
            _download_file_verified(
                f"{url_root}/{fname}",
                target_dir / fname,
                pins[fname],
                allow_http_localhost=allow_http_localhost,
            )
        return _verify_dir(target_dir, resolved_spec, expected_manifest)
    except Exception:
        # Never leave a partial/unverified directory looking valid.
        manifest_dest.unlink(missing_ok=True)
        raise


def resolve_model(
    model_or_name: str | Path,
    *,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    manifest_sha256: str | None = None,
) -> Path:
    """Resolve a local path or registered model name to a verified local directory."""
    if isinstance(model_or_name, Path) or (
        isinstance(model_or_name, str) and (os.sep in model_or_name or Path(model_or_name).is_dir())
    ):
        p = Path(model_or_name)
        if not p.is_dir():
            raise ModelUnavailable(f"Local model directory not found: {p}")
        return _verify_dir(p, None, manifest_sha256)

    if not isinstance(model_or_name, str):
        raise ModelUnavailable(f"Unknown model name or missing directory: {model_or_name!r}")
    canonical = resolve_model_name(model_or_name)
    if canonical not in MODEL_REGISTRY:
        raise ModelUnavailable(f"Unknown model name or missing directory: {model_or_name!r}")

    spec = MODEL_REGISTRY[canonical]
    cached = Path(cache_dir or default_cache_dir()) / spec.name
    if (cached / "model.json").is_file():
        return _verify_dir(cached, spec, manifest_sha256 or spec.manifest_sha256)
    return download_model(
        spec,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        manifest_sha256=manifest_sha256,
    )
