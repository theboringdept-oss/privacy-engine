"""Tests for NativeOnnxDetector (all parameter sizes) and pluggable adapters."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from privacy_engine import (
    CATEGORIES,
    CallableDetector,
    GlinerDetector,
    HuggingFaceTokenDetector,
    ModelUnavailable,
    NativeOnnxDetector,
    PresidioDetector,
    PrivacyEngine,
    Registration,
)
from privacy_engine.detectors import load_manifest_and_graph
from privacy_engine.detectors.features import VERSION, WIDTH
from privacy_engine.detectors.heads import TOTAL
from privacy_engine.types import Finding

try:
    import numpy as np
except ImportError:
    np = None


def _write_export(root: Path, *, parameters=3_459_461, name="native-large", source="large", depth=4):
    payload = b"INERT-ONNX-TEST-BYTES-" + str(parameters).encode()
    digest = sha256(payload).hexdigest()
    (root / "detector.onnx").write_bytes(payload)
    manifest = {
        "name": name,
        "parameters": parameters,
        "features": VERSION,
        "format": "onnx-17",
        "input_width": WIDTH,
        "depth": depth,
        "source": source,
        "categories": list(CATEGORIES),
        "decoder": {"floor": 0.36, "risk_cut": 0.72, "temperature": 1.0},
        "sha256": digest,
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (root / "model.json").write_bytes(raw)
    return sha256(raw).hexdigest()


class TestNativeLoader(unittest.TestCase):
    def test_missing_native_fails_closed_no_silent_fallback(self):
        old_dir = os.environ.pop("PRIVACY_ENGINE_MODEL_DIR", None)
        old_def = os.environ.pop("PRIVACY_ENGINE_DEFAULT_DIR", None)
        try:
            with self.assertRaises(ModelUnavailable):
                PrivacyEngine(model="native")
            with self.assertRaises(ModelUnavailable):
                PrivacyEngine(model="default")
            with self.assertRaises(ModelUnavailable):
                PrivacyEngine(model="/nonexistent/path/to/model")
        finally:
            if old_dir is not None:
                os.environ["PRIVACY_ENGINE_MODEL_DIR"] = old_dir
            if old_def is not None:
                os.environ["PRIVACY_ENGINE_DEFAULT_DIR"] = old_def

    def test_accepts_900k_346m_and_custom_parameter_counts(self):
        for params, tag in ((900_565, "independent"), (3_459_461, "large"), (1_234_567, "custom")):
            with TemporaryDirectory() as tmp:
                p = Path(tmp)
                pin = _write_export(p, parameters=params, name=f"native-{tag}", source=tag)
                info, dec, data = load_manifest_and_graph(p, Registration(p, pin))
                self.assertEqual(info.parameters, params)
                self.assertEqual(info.manifest_sha256, pin)
                self.assertTrue(data.startswith(b"INERT-ONNX-TEST-BYTES-"))
                self.assertEqual(dec["temperature"], 1.0)

    def test_rejects_bad_pin_tampered_graph_and_symlink(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            _write_export(p)
            with self.assertRaises(ModelUnavailable):
                load_manifest_and_graph(p, Registration(p, "0" * 64))

            # Tamper graph bytes
            (p / "detector.onnx").write_bytes(b"TAMPERED")
            with self.assertRaises(ModelUnavailable):
                load_manifest_and_graph(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            _write_export(p)
            real = p / "real.onnx"
            (p / "detector.onnx").rename(real)
            (p / "detector.onnx").symlink_to(real)
            with self.assertRaises(ModelUnavailable):
                load_manifest_and_graph(p)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_mock_runtime_executes_and_rejects_nan(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            pin = _write_export(p, parameters=3_459_461)

            def good_runtime(_bytes):
                return lambda feats: np.zeros((1, feats.shape[1], TOTAL), dtype=np.float32)

            det = NativeOnnxDetector.from_path(p, Registration(p, pin), runtime=good_runtime)
            self.assertEqual(det.info.parameters, 3_459_461)

            def bad_runtime(_bytes):
                return lambda feats: np.full((1, feats.shape[1], TOTAL), np.nan, dtype=np.float32)

            with self.assertRaises(ModelUnavailable):
                NativeOnnxDetector.from_path(p, Registration(p, pin), runtime=bad_runtime)


class TestPluggableAdapters(unittest.TestCase):
    def test_callable_detector_integrates_with_engine(self):
        det = CallableDetector(
            "emp_code",
            lambda t: [Finding(t.index("EMP-99"), t.index("EMP-99") + 6, "employee_id", 1.0)]
            if "EMP-99" in t
            else [],
        )
        eng = PrivacyEngine(detectors=[det])
        res = eng.protect("Assigned to EMP-99.")
        self.assertTrue(res.allowed)
        self.assertNotIn("EMP-99", res.require())
        res.session.close()

    def test_broken_detector_fails_closed(self):
        def boom(_text):
            raise RuntimeError("detector crashed")

        eng = PrivacyEngine(detectors=[CallableDetector("boom", boom)])
        res = eng.protect("hello world")
        self.assertFalse(res.allowed)

    def test_hf_adapter_with_stub_pipeline(self):
        def stub_pipe(chunk):
            idx = chunk.find("Kestrel Marlow")
            if idx < 0:
                return []
            return [{"entity_group": "B-PER", "start": idx, "end": idx + 14, "score": 0.95}]

        det = HuggingFaceTokenDetector("stub-model", pipeline_fn=stub_pipe)
        eng = PrivacyEngine(detectors=[det])
        res = eng.protect("Speak with Kestrel Marlow tomorrow.")
        self.assertTrue(res.allowed)
        self.assertNotIn("Kestrel Marlow", res.require())
        res.session.close()

    def test_gliner_adapter_with_stub_model(self):
        class StubGliner:
            def predict_entities(self, text, labels, threshold=0.5):
                idx = text.find("Zephyr Labs")
                if idx < 0:
                    return []
                return [{"label": "organisation", "start": idx, "end": idx + 11, "score": 0.88}]

        det = GlinerDetector("stub-gliner", model=StubGliner())
        eng = PrivacyEngine(detectors=[det])
        res = eng.protect("Invoice from Zephyr Labs.")
        self.assertTrue(res.allowed)
        self.assertNotIn("Zephyr Labs", res.require())
        res.session.close()

    def test_presidio_adapter_with_stub_analyzer(self):
        class StubAnalyzer:
            def analyze(self, text, language="en", entities=None, score_threshold=0.4):
                idx = text.find("Nora Vance")
                if idx < 0:
                    return []
                return [SimpleNamespace(entity_type="PERSON", start=idx, end=idx + 10, score=0.9)]

        det = PresidioDetector(analyzer=StubAnalyzer())
        eng = PrivacyEngine(detectors=[det])
        res = eng.protect("Ping Nora Vance soon.")
        self.assertTrue(res.allowed)
        self.assertNotIn("Nora Vance", res.require())
        res.session.close()

    def test_missing_optional_adapter_deps_raise_model_unavailable(self):
        import sys
        from unittest.mock import patch

        with patch.dict(
            sys.modules,
            {"transformers": None, "gliner": None, "presidio_analyzer": None},
        ):
            with self.assertRaises(ModelUnavailable):
                HuggingFaceTokenDetector("nonexistent/model")
            with self.assertRaises(ModelUnavailable):
                GlinerDetector("nonexistent/model")
            with self.assertRaises(ModelUnavailable):
                PresidioDetector()


class TestTransformerLoader(unittest.TestCase):
    def _write_tf_export(self, root: Path, *, labels=None, max_length=64, stride=32, bad_tok_hash=False):
        from privacy_engine.detectors.transformer import FORMAT_TRANSFORMER

        onnx_bytes = b"INERT-TF-ONNX-BYTES"
        tok_bytes = b'{"model":{}}'
        (root / "detector.onnx").write_bytes(onnx_bytes)
        (root / "tokenizer.json").write_bytes(tok_bytes)
        labels = labels or ["O", "B-person", "I-person", "B-email"]
        manifest = {
            "name": "test-tf",
            "parameters": 13_500_000,
            "format": FORMAT_TRANSFORMER,
            "labels": labels,
            "max_length": max_length,
            "stride": stride,
            "decoder": {"threshold": 0.5, "temperature": 1.0},
            "sha256": sha256(onnx_bytes).hexdigest(),
            "tokenizer_sha256": "0" * 64 if bad_tok_hash else sha256(tok_bytes).hexdigest(),
        }
        raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        (root / "model.json").write_bytes(raw)
        return sha256(raw).hexdigest()

    def test_transformer_manifest_validation_and_bad_tokenizer_hash(self):
        from privacy_engine.detectors import load_transformer_manifest

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            pin = self._write_tf_export(p)
            info, cfg, onnx_b, tok_b = load_transformer_manifest(p, Registration(p, pin))
            self.assertEqual(info.name, "test-tf")
            self.assertEqual(cfg["max_length"], 64)
            self.assertEqual(onnx_b, b"INERT-TF-ONNX-BYTES")
            self.assertEqual(tok_b, b'{"model":{}}')

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            self._write_tf_export(p, bad_tok_hash=True)
            with self.assertRaises(ModelUnavailable):
                load_transformer_manifest(p)

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            self._write_tf_export(p, labels=["O", "B-not_a_real_cat"])
            with self.assertRaises(ModelUnavailable):
                load_transformer_manifest(p)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_transformer_sliding_window_decode_and_dispatch(self):
        from privacy_engine.detectors import NativeTransformerDetector, load_native_detector

        vocab = {}

        class StubTok:
            def token_to_id(self, sym):
                return {"[CLS]": 101, "[SEP]": 102}.get(sym)

            def encode(self, text, add_special_tokens=False):
                ids, offsets = [], []
                pos = 0
                for tok in text.split(" "):
                    if tok:
                        if tok not in vocab:
                            vocab[tok] = 200 + len(vocab)
                        ids.append(vocab[tok])
                        offsets.append((pos, pos + len(tok)))
                    pos += len(tok) + 1
                return SimpleNamespace(ids=ids, offsets=offsets)

        tok = StubTok()
        tok.encode("Alice Tan")
        alice_id, tan_id = vocab["Alice"], vocab["Tan"]

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            pin = self._write_tf_export(p, max_length=16, stride=8)

            def stub_rt(_bytes):
                def run(input_ids, attention_mask, token_type_ids=None):
                    b, s = input_ids.shape
                    logits = np.zeros((b, s, 4), dtype=np.float32)
                    logits[:, :, 0] = 5.0  # default O
                    for r in range(b):
                        for j in range(s):
                            tid = int(input_ids[r, j])
                            if tid == alice_id:
                                logits[r, j, 0] = -2.0
                                logits[r, j, 1] = 6.0
                            elif tid == tan_id:
                                logits[r, j, 0] = -2.0
                                logits[r, j, 2] = 6.0
                    return logits
                return run

            det = NativeTransformerDetector.from_path(
                p, Registration(p, pin), runtime=stub_rt, tokenizer=tok
            )
            found = det("Hi Alice Tan how are you")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].category, "person")
            self.assertEqual("Hi Alice Tan how are you"[found[0].start : found[0].end], "Alice Tan")

            # Multi-window stitching (> max_length=16 including CLS/SEP)
            long_text = "word " * 16 + "Alice Tan" + " tail" * 10
            long_found = det(long_text)
            self.assertEqual(len(long_found), 1)
            self.assertEqual(long_text[long_found[0].start : long_found[0].end], "Alice Tan")

            # Verify unsupported manifest format fails closed in load_native_detector
            (p / "model.json").write_bytes(b'{"format":"unknown-v99"}')
            with self.assertRaises(ModelUnavailable):
                load_native_detector(p)


if __name__ == "__main__":
    unittest.main()
