"""Native ONNX Transformer BIO token-classifier loader (zero PyTorch at inference).

Runtime dependencies: ``onnxruntime``, ``tokenizers``, and ``numpy`` (all lazy-imported).
Expected directory layout: ``model.json``, ``detector.onnx``, ``tokenizer.json``.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re

from ..taxonomy import CATEGORIES, role_of
from ..types import Finding
from .native import ModelInfo, ModelUnavailable, Registration, _read, _reject, _resolve_target, _unique

FORMAT_TRANSFORMER = "onnx-transformer-v1"
_VALID_CATS = frozenset(CATEGORIES[1:])
_CAT_TO_ID = {c: i for i, c in enumerate(CATEGORIES)}


def _validate_labels(labels) -> list[tuple[str, str]]:
    """Validate BIO label list and return ``(tag_prefix, category)`` pairs."""
    if type(labels) is not list or len(labels) < 2:
        raise ValueError("invalid labels list")
    parsed: list[tuple[str, str]] = []
    for raw in labels:
        if type(raw) is not str:
            raise ValueError("non-string label")
        if raw == "O":
            parsed.append(("O", "outside"))
        elif len(raw) > 2 and raw[1] == "-" and raw[0] in ("B", "I"):
            cat = raw[2:]
            if cat not in _VALID_CATS:
                raise ValueError(f"unknown category in label: {raw}")
            parsed.append((raw[0], cat))
        else:
            raise ValueError(f"unsupported label format: {raw}")
    if parsed[0] != ("O", "outside"):
        raise ValueError("label 0 must be 'O'")
    return parsed


def load_transformer_manifest(
    model,
    registration: Registration | None = None,
) -> tuple[ModelInfo, dict, bytes, bytes]:
    try:
        directory, expected_pin = _resolve_target(model, registration)
        raw = _read(directory, "model.json", 64_000)
        manifest_pin = sha256(raw).hexdigest()
        if expected_pin is not None and manifest_pin != expected_pin:
            raise ValueError("manifest pin mismatch")
        meta = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_reject)
        if type(meta) is not dict or meta.get("format") != FORMAT_TRANSFORMER:
            raise ValueError("incompatible transformer format")
        parsed_labels = _validate_labels(meta.get("labels"))
        max_length = meta.get("max_length")
        stride = meta.get("stride")
        if type(max_length) is not int or not 16 <= max_length <= 4096:
            raise ValueError("invalid max_length")
        if type(stride) is not int or not 8 <= stride <= max_length:
            raise ValueError("invalid stride")
        decoder = meta.get("decoder")
        if type(decoder) is not dict or not {"threshold", "temperature"} <= set(decoder):
            raise ValueError("invalid decoder config")
        threshold = decoder["threshold"]
        temperature = decoder["temperature"]
        if (
            type(threshold) not in (int, float)
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError("invalid threshold")
        if (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or not 0.25 <= temperature <= 5.0
        ):
            raise ValueError("invalid temperature")

        digest = meta.get("sha256")
        tok_digest = meta.get("tokenizer_sha256")
        if type(digest) is not str or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("invalid graph sha256")
        if type(tok_digest) is not str or not re.fullmatch("[0-9a-f]{64}", tok_digest):
            raise ValueError("invalid tokenizer sha256")

        tok_bytes = _read(directory, "tokenizer.json", 16 * 1024 * 1024)
        if sha256(tok_bytes).hexdigest() != tok_digest:
            raise ValueError("tokenizer sha256 mismatch")

        onnx_bytes = _read(directory, "detector.onnx", 512 * 1024 * 1024)
        if sha256(onnx_bytes).hexdigest() != digest:
            raise ValueError("graph sha256 mismatch")

        params = meta.get("parameters")
        if params is not None and (type(params) is not int or params <= 0):
            raise ValueError("invalid parameters count")
        source = meta.get("source")
        if source is not None and type(source) is not str:
            raise ValueError("invalid source tag")
        label = meta.get("name")
        if type(label) is not str or not label:
            label = f"transformer-{source}" if source else "transformer"

        cfg = {
            "labels": meta["labels"],
            "parsed_labels": parsed_labels,
            "max_length": max_length,
            "stride": stride,
            "threshold": float(threshold),
            "temperature": float(temperature),
            "cls_id": meta.get("cls_id"),
            "sep_id": meta.get("sep_id"),
            "pad_id": meta.get("pad_id", 0),
            "has_token_type_ids": bool(meta.get("has_token_type_ids", False)),
        }
        info = ModelInfo(
            name=label,
            parameters=params,
            graph_sha256=digest,
            manifest_sha256=manifest_pin,
            source=source,
            depth=meta.get("depth"),
        )
        return info, cfg, onnx_bytes, tok_bytes
    except ModelUnavailable:
        raise
    except Exception:
        raise ModelUnavailable("Invalid, missing, or unverified local ONNX transformer") from None


class TransformerPythonRuntime:
    """CPU-only ONNX Runtime session for BIO transformer graphs."""

    def __init__(self, data: bytes, *, num_labels: int, threads: int = 1):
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
        self.input_names = {inp.name for inp in self.net.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.input_names:
            raise ValueError("missing required input_ids/attention_mask inputs")
        (out,) = self.net.get_outputs()
        if out.type != "tensor(float)" or len(out.shape) != 3 or out.shape[-1] != num_labels:
            raise ValueError("incompatible transformer logits output shape")
        self.out_name = out.name

    def __call__(self, input_ids, attention_mask, token_type_ids=None):
        feed = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            import numpy as np

            feed["token_type_ids"] = (
                token_type_ids
                if token_type_ids is not None
                else np.zeros_like(input_ids, dtype=np.int64)
            )
        (output,) = self.net.run([self.out_name], feed)
        return output


def _sliding_windows(n: int, limit: int, stride: int) -> list[tuple[int, int]]:
    if n <= limit:
        return [(0, n)] if n else []
    out = [(i, i + limit) for i in range(0, n - limit + 1, stride)]
    if out[-1][1] != n:
        out.append((n - limit, n))
    return out


def decode_bio_logits(
    logits,
    offsets: list[tuple[int, int]],
    parsed_labels: list[tuple[str, str]],
    *,
    threshold: float = 0.5,
    temperature: float = 1.0,
) -> list[Finding]:
    """Decode ``(N, num_labels)`` logits + char offsets into merged ``Finding`` spans."""
    import numpy as np

    if len(offsets) == 0:
        return []
    from .._accel import get_rust

    rs = get_rust()
    if rs is not None:
        rs_labels = [
            (0 if pre == "O" else (1 if pre == "B" else 2), _CAT_TO_ID[cat])
            for pre, cat in parsed_labels
        ]
        raw_hits = rs.decode_bio_logits_bytes(
            np.ascontiguousarray(logits, dtype=np.float32).tobytes(),
            list(offsets),
            rs_labels,
            float(threshold),
            float(temperature),
        )
        return [
            Finding(a, b, cat, conf, orig, role)
            for a, b, cat, conf, orig, role, _risk, _amb in raw_hits
        ]
    scaled = logits.astype(np.float32) / float(temperature)
    shifted = scaled - scaled.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=-1, keepdims=True)
    tags = probs.argmax(axis=-1)
    scores = probs.max(axis=-1)

    findings: list[Finding] = []
    cur_start: int | None = None
    cur_end: int | None = None
    cur_cat: str | None = None
    cur_conf: float = 1.0

    def flush():
        nonlocal cur_start, cur_end, cur_cat, cur_conf
        if cur_cat is not None and cur_start is not None and cur_end is not None and cur_end > cur_start:
            findings.append(
                Finding(cur_start, cur_end, cur_cat, float(cur_conf), "neural", role_of(cur_cat))
            )
        cur_start = cur_end = cur_cat = None
        cur_conf = 1.0

    for idx, (a, b) in enumerate(offsets):
        if b <= a:
            flush()
            continue
        prefix, cat = parsed_labels[int(tags[idx])]
        prob = float(scores[idx])
        if prefix == "O" or prob < threshold:
            flush()
            continue
        if prefix == "B" or cur_cat != cat:
            flush()
            cur_start, cur_end, cur_cat, cur_conf = a, b, cat, prob
        else:
            cur_end = b
            cur_conf = min(cur_conf, prob)
    flush()
    return findings


class NativeTransformerDetector:
    """Zero-PyTorch native ONNX Transformer BIO detector."""

    origin = "neural"

    def __init__(
        self,
        onnx_bytes: bytes,
        tok_bytes: bytes,
        config: dict,
        info: ModelInfo | None = None,
        *,
        runtime=None,
        tokenizer=None,
        threads: int = 1,
        probe: bool = True,
    ):
        try:
            import numpy  # noqa: F401
        except ImportError:
            raise ModelUnavailable(
                "NumPy not installed. Install with: pip install privacy-engine[onnx]"
            ) from None

        self.info = info or ModelInfo("transformer", None, None, None)
        self._config = dict(config)
        self._parsed_labels = list(config["parsed_labels"])
        self._max_length = int(config["max_length"])
        self._stride = int(config["stride"])
        self._threshold = float(config["threshold"])
        self._temperature = float(config["temperature"])
        self._has_token_type_ids = bool(config.get("has_token_type_ids", False))

        if tokenizer is not None:
            self._tok = tokenizer
        else:
            try:
                from tokenizers import Tokenizer
            except ImportError:
                raise ModelUnavailable(
                    "tokenizers not installed. Install with: pip install privacy-engine[onnx]"
                ) from None
            self._tok = Tokenizer.from_buffer(tok_bytes)
            self._tok.no_truncation()
            self._tok.no_padding()

        cls_id = config.get("cls_id")
        if cls_id is None:
            for sym in ("[CLS]", "<s>"):
                cls_id = self._tok.token_to_id(sym)
                if cls_id is not None:
                    break
        sep_id = config.get("sep_id")
        if sep_id is None:
            for sym in ("[SEP]", "</s>"):
                sep_id = self._tok.token_to_id(sym)
                if sep_id is not None:
                    break
        self._cls_id = cls_id
        self._sep_id = sep_id
        self._has_special = cls_id is not None and sep_id is not None

        if runtime is None:
            self._net = TransformerPythonRuntime(
                onnx_bytes, num_labels=len(self._parsed_labels), threads=threads
            )
        else:
            self._net = runtime(onnx_bytes)

        if probe:
            self("Hello world test.")

    @classmethod
    def from_path(
        cls,
        model,
        registration: Registration | None = None,
        *,
        runtime=None,
        tokenizer=None,
        threads: int = 1,
        probe: bool = True,
    ) -> NativeTransformerDetector:
        info, cfg, onnx_bytes, tok_bytes = load_transformer_manifest(model, registration)
        try:
            return cls(
                onnx_bytes,
                tok_bytes,
                cfg,
                info,
                runtime=runtime,
                tokenizer=tokenizer,
                threads=threads,
                probe=probe,
            )
        except ModelUnavailable:
            raise
        except Exception:
            raise ModelUnavailable("Native ONNX transformer failed contract verification") from None

    def scores(self, text: str):
        import numpy as np

        enc = self._tok.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        offsets = list(enc.offsets)
        if not ids:
            return [], np.empty((0, len(self._parsed_labels)), dtype=np.float32)

        inner_max = self._max_length - (2 if self._has_special else 0)
        win_stride = min(self._stride, inner_max)
        wins = _sliding_windows(len(ids), inner_max, win_stride)

        n = len(ids)
        num_labels = len(self._parsed_labels)
        stitched = np.empty((n, num_labels), dtype=np.float32)
        best_margin = np.full(n, -1, dtype=np.int32)

        seqs = []
        for i, j in wins:
            chunk_ids = ids[i:j]
            seqs.append([self._cls_id] + chunk_ids + [self._sep_id] if self._has_special else chunk_ids)

        if len(seqs) > 1 and all(len(s) == len(seqs[0]) for s in seqs):
            arr = np.asarray(seqs, dtype=np.int64)
            mask = np.ones_like(arr, dtype=np.int64)
            tti = np.zeros_like(arr, dtype=np.int64) if self._has_token_type_ids else None
            batch_out = self._net(arr, mask, tti) if self._has_token_type_ids else self._net(arr, mask)
            if (
                type(batch_out) is not np.ndarray
                or batch_out.dtype != np.float32
                or batch_out.shape != (len(seqs), len(seqs[0]), num_labels)
                or not np.isfinite(batch_out).all()
            ):
                raise ValueError("Invalid transformer output tensor")
            win_outs = [batch_out[k] for k in range(len(seqs))]
        else:
            win_outs = []
            for seq in seqs:
                arr = np.asarray([seq], dtype=np.int64)
                mask = np.ones((1, len(seq)), dtype=np.int64)
                tti = np.zeros((1, len(seq)), dtype=np.int64) if self._has_token_type_ids else None
                out = self._net(arr, mask, tti) if self._has_token_type_ids else self._net(arr, mask)
                if (
                    type(out) is not np.ndarray
                    or out.dtype != np.float32
                    or out.shape != (1, len(seq), num_labels)
                    or not np.isfinite(out).all()
                ):
                    raise ValueError("Invalid transformer output tensor")
                win_outs.append(out[0])

        for (i, j), out0 in zip(wins, win_outs, strict=True):
            inner_out = out0[1:-1] if self._has_special else out0
            span_len = j - i
            idx_range = np.arange(span_len)
            margin = np.minimum(idx_range, idx_range[::-1])
            take = margin > best_margin[i:j]
            stitched[i:j][take] = inner_out[take]
            best_margin[i:j][take] = margin[take]

        return offsets, stitched

    def __call__(self, text: str) -> list[Finding]:
        if not text.strip():
            return []
        offsets, logits = self.scores(text)
        raw_found = decode_bio_logits(
            logits,
            offsets,
            self._parsed_labels,
            threshold=self._threshold,
            temperature=self._temperature,
        )
        cleaned: list[Finding] = []
        for f in raw_found:
            a, b = f.start, f.end
            while a < b and text[a].isspace():
                a += 1
            while b > a and text[b - 1].isspace():
                b -= 1
            if b > a:
                cleaned.append(
                    f if (a == f.start and b == f.end) else Finding(a, b, f.category, f.confidence, f.origin, f.role)
                )
        return cleaned

    def predict_batch(self, texts) -> list[list[Finding]]:
        return [self(t) for t in texts]
