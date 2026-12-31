"""Native ONNX loader for all ``source-token-v1`` / ``onnx-17`` Tagger exports.

Supports 900K, 3.46M, and custom-sized exports without hardcoding one parameter
count, while preserving fail-closed validation: non-symlink bounded reads,
unique JSON keys, exact feature/category contract, SHA-256 verification of the
graph against ``model.json``, optional manifest SHA-256 pinning, and strict
CPU-only ONNX Runtime checks. Never silently downgrades to rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re

from ..taxonomy import CATEGORIES
from ..types import ProtectionError
from .decode import interpret, select_windows
from .features import VERSION, WIDTH, encode, split, windows
from .heads import TOTAL


class ModelUnavailable(ProtectionError):
    """A requested model, pin, or runtime contract is missing or invalid."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    name: str
    parameters: int | None
    graph_sha256: str | None
    manifest_sha256: str | None
    source: str | None = None
    depth: int | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Registration:
    """Trusted local directory plus optional independently obtained manifest pin."""

    directory: Path | str
    manifest_sha256: str | None = None


def _unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("duplicate manifest key")
    return d


def _reject(_):
    raise ValueError("nonfinite manifest number")


def _read(directory: Path, filename: str, limit: int) -> bytes:
    file = directory / filename
    if not file.is_file() or file.is_symlink():
        raise ValueError("missing or symlinked model file")
    with file.open("rb") as fd:
        data = fd.read(limit + 1)
    if not 0 < len(data) <= limit:
        raise ValueError("model file size out of bounds")
    return data


def _resolve_target(model, registration):
    if registration is not None:
        if type(registration) is not Registration:
            raise ValueError("invalid registration")
        directory = Path(registration.directory)
        pin = registration.manifest_sha256
        if not str(directory).strip():
            raise ValueError("empty model directory")
        if pin is not None and (type(pin) is not str or not re.fullmatch("[0-9a-f]{64}", pin)):
            raise ValueError("invalid manifest sha256 pin")
        return directory, pin

    if model in ("native", "default"):
        path = os.environ.get("PRIVACY_ENGINE_MODEL_DIR") or os.environ.get("PRIVACY_ENGINE_DEFAULT_DIR")
        pin = os.environ.get("PRIVACY_ENGINE_MANIFEST_SHA256")
        if not path or not Path(path).is_absolute():
            raise ModelUnavailable(
                "Native model directory not configured. Pass model=/path/to/export, "
                "set PRIVACY_ENGINE_MODEL_DIR, or use model='rules'."
            )
        if pin is not None and (not re.fullmatch("[0-9a-f]{64}", pin)):
            raise ValueError("invalid PRIVACY_ENGINE_MANIFEST_SHA256")
        return Path(path), pin

    if not isinstance(model, (str, Path)) or not str(model).strip():
        raise ValueError("invalid model selector")
    if isinstance(model, str) and not Path(model).is_dir():
        from ..hub import MODEL_REGISTRY, resolve_model, resolve_model_name

        canonical = resolve_model_name(model)
        if canonical in MODEL_REGISTRY:
            spec = MODEL_REGISTRY[canonical]
            resolved_dir = resolve_model(canonical)
            return resolved_dir, spec.manifest_sha256
    return Path(model), None


def load_manifest_and_graph(model, registration=None) -> tuple[ModelInfo, dict, bytes]:
    try:
        directory, expected_pin = _resolve_target(model, registration)
        raw = _read(directory, "model.json", 64_000)
        manifest_pin = sha256(raw).hexdigest()
        if expected_pin is not None and manifest_pin != expected_pin:
            raise ValueError("manifest pin mismatch")
        meta = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject)
        if (
            type(meta) is not dict
            or meta.get("features") != VERSION
            or meta.get("format") != "onnx-17"
            or type(meta.get("input_width")) is not int
            or meta["input_width"] != WIDTH
            or type(meta.get("categories")) is not list
            or meta["categories"] != list(CATEGORIES)
        ):
            raise ValueError("incompatible manifest contract")
        depth = meta.get("depth")
        if type(depth) is not int or not 1 <= depth <= 64:
            raise ValueError("invalid depth")
        rules = meta.get("decoder")
        if type(rules) is not dict or set(rules) != {"floor", "risk_cut", "temperature"}:
            raise ValueError("invalid decoder config")
        if not all(type(n) in (int, float) and math.isfinite(n) for n in rules.values()):
            raise ValueError("nonfinite decoder config")
        if not (0 <= rules["floor"] <= 1 and 0 <= rules["risk_cut"] <= 1 and 0.25 <= rules["temperature"] <= 5):
            raise ValueError("decoder config out of bounds")
        digest = meta.get("sha256")
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid graph digest")
        params = meta.get("parameters")
        if params is not None and (type(params) is not int or params <= 0):
            raise ValueError("invalid parameters count")
        source = meta.get("source")
        if source is not None and type(source) is not str:
            raise ValueError("invalid source tag")
        data = _read(directory, "detector.onnx", 256 * 1024 * 1024)
        if sha256(data).hexdigest() != digest:
            raise ValueError("graph sha256 mismatch")
        label = meta.get("name")
        if type(label) is not str or not label:
            label = f"native-{source}" if source else "native"
        info = ModelInfo(
            name=label,
            parameters=params,
            graph_sha256=digest,
            manifest_sha256=manifest_pin,
            source=source,
            depth=depth,
        )
        return info, rules.copy(), data
    except ModelUnavailable:
        raise
    except Exception:
        raise ModelUnavailable("Invalid, missing, or unverified local ONNX detector") from None


class PythonRuntime:
    """CPU-only ONNX Runtime session with telemetry disabled and no fallback."""

    def __init__(self, data: bytes, *, threads: int = 1):
        try:
            import onnxruntime as ort
        except ImportError:
            raise ModelUnavailable(
                "ONNX Runtime not installed. Install with: pip install privacy-engine[onnx]"
            ) from None

        if type(threads) is not int or not 1 <= threads <= 64:
            raise ValueError("invalid thread count")
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 4
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.net = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
        self.net.disable_fallback()
        if self.net.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("non-CPU provider selected")
        (x,) = self.net.get_inputs()
        (y,) = self.net.get_outputs()
        if (
            (x.name, x.type) != ("tokens", "tensor(int64)")
            or (y.name, y.type) != ("scores", "tensor(float)")
            or len(x.shape) != 3
            or x.shape[-1] != WIDTH
            or len(y.shape) != 3
            or y.shape[-1] != TOTAL
        ):
            raise ValueError("incompatible ONNX tensor signature")

    def __call__(self, features):
        (output,) = self.net.run(["scores"], {"tokens": features})
        return output


class NativeOnnxDetector:
    """Callable detector wrapping a verified ``source-token-v1`` ONNX graph."""

    origin = "neural"

    def __init__(
        self,
        data: bytes,
        decoder: dict,
        info: ModelInfo | None = None,
        *,
        runtime=None,
        threads: int = 1,
        probe: bool = True,
    ):
        self.info = info or ModelInfo("native", None, None, None)
        self.rule = decoder.copy()
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise ModelUnavailable(
                "NumPy not installed. Install with: pip install privacy-engine[onnx]"
            ) from None
        if runtime is None:
            self.net = PythonRuntime(data, threads=threads)
        else:
            self.net = runtime(data)
        if probe:
            self("test")
            self("test " * 161)

    @classmethod
    def from_path(
        cls,
        model,
        registration: Registration | None = None,
        *,
        runtime=None,
        threads: int = 1,
        probe: bool = True,
    ) -> NativeOnnxDetector:
        info, decoder, data = load_manifest_and_graph(model, registration)
        try:
            return cls(data, decoder, info, runtime=runtime, threads=threads, probe=probe)
        except ModelUnavailable:
            raise
        except Exception:
            raise ModelUnavailable("Native ONNX detector failed contract verification") from None

    def scores(self, text: str):
        import numpy as np

        from .._accel import get_rust

        rs = get_rust()
        if rs is not None:
            loc, raw, n, w = rs.encode_features_bytes(text)
            if n > 4096:
                raise ValueError("Token limit exceeded")
            if not n:
                return loc, np.empty((0, TOTAL), np.float32)
            matrix = np.frombuffer(raw, dtype=np.int64).reshape((n, w))
        else:
            loc = split(text)
            if len(loc) > 4096:
                raise ValueError("Token limit exceeded")
            if not loc:
                return loc, np.empty((0, TOTAL), np.float32)
            matrix = encode(text, loc)
        offsets = windows(len(loc))
        results = []
        for i, j in offsets:
            output = self.net(matrix[None, i:j])
            if (
                type(output) is not np.ndarray
                or output.dtype != np.float32
                or output.shape != (1, j - i, TOTAL)
                or not np.isfinite(output).all()
            ):
                raise ValueError("Invalid local output tensor")
            results.append(output[0].copy())
        scores = select_windows(offsets, results, len(loc)) if len(offsets) > 1 else results[0]
        return loc, scores

    def __call__(self, text: str):
        loc, scores = self.scores(text)
        return interpret(scores, loc, **self.rule)

    def predict_batch(self, texts):
        return [self(t) for t in texts]


def load_native_detector(
    model,
    registration: Registration | None = None,
    *,
    runtime=None,
    threads: int = 1,
    probe: bool = True,
):
    """Peek ``model.json['format']`` and dispatch to the matching native ONNX detector."""
    try:
        directory, expected_pin = _resolve_target(model, registration)
        raw = _read(directory, "model.json", 64_000)
        meta = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject)
        fmt = meta.get("format") if type(meta) is dict else None
    except ModelUnavailable:
        raise
    except Exception:
        raise ModelUnavailable("Invalid, missing, or unverified local ONNX detector") from None

    resolved_reg = (
        registration
        if registration is not None
        else (Registration(directory, expected_pin) if expected_pin is not None else None)
    )
    if fmt == "onnx-transformer-v1":
        from .transformer import NativeTransformerDetector

        return NativeTransformerDetector.from_path(
            directory, registration=resolved_reg, runtime=runtime, threads=threads, probe=probe
        )
    if fmt == "onnx-17":
        return NativeOnnxDetector.from_path(
            directory, registration=resolved_reg, runtime=runtime, threads=threads, probe=probe
        )
    raise ModelUnavailable("Unsupported native model manifest format")
