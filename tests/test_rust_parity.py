"""Parity tests between optional Rust accelerator (_privacy_engine_rs) and pure Python."""

import json
import os
from pathlib import Path
import unittest

os.environ.pop("PRIVACY_ENGINE_NO_RUST", None)
from privacy_engine._accel import get_rust  # noqa: E402
from privacy_engine.taxonomy import CATEGORIES  # noqa: E402

try:
    import numpy as np
except ImportError:
    np = None

_RS = get_rust()


@unittest.skipIf(_RS is None or np is None, "Rust accelerator or numpy not installed")
class TestRustParity(unittest.TestCase):
    def test_encode_features_bit_exact(self):
        from privacy_engine.detectors.features import encode, split

        samples = [
            "Hello Alice Tan, email alice.tan@example.invalid or +1 (415) 555-0192!",
            "Tab\tcol1\t\tcol2 | 1234567890 €99.50\nLine 2: José García — (ID #42)",
            "Symbols: @+:/-.,#$%()|_ [] {} ; • = 2026-12-30",
        ]
        panel_a = Path("local/eval/panels/panel_a_indist.jsonl")
        if panel_a.exists():
            for line in panel_a.read_text(encoding="utf-8").splitlines()[:100]:
                if line.strip():
                    samples.append(json.loads(line)["text"])

        for s in samples:
            py_locs = split(s)
            py_mat = encode(s, py_locs)
            rs_locs, rs_flat, rs_n, rs_w = _RS.encode_features(s)
            self.assertEqual(rs_locs, py_locs)
            rs_mat = np.asarray(rs_flat, dtype=np.int64).reshape((rs_n, rs_w))
            self.assertEqual(rs_mat.shape, py_mat.shape)
            if py_mat.size:
                diff = int(np.max(np.abs(rs_mat - py_mat)))
                self.assertEqual(diff, 0, f"Feature mismatch on {s[:60]!r}")
            bs_locs, bs_raw, bs_n, bs_w = _RS.encode_features_bytes(s)
            self.assertEqual(bs_locs, py_locs)
            bs_mat = np.frombuffer(bs_raw, dtype=np.int64).reshape((bs_n, bs_w))
            self.assertEqual(bs_mat.shape, py_mat.shape)
            if py_mat.size:
                self.assertEqual(int(np.max(np.abs(bs_mat - py_mat))), 0)

    def test_decode_interpret_and_bio_parity(self):
        from privacy_engine.detectors.decode import interpret
        from privacy_engine.detectors.heads import TOTAL
        from privacy_engine.detectors.transformer import _validate_labels, decode_bio_logits

        rng = np.random.default_rng(7)
        n = 48
        locs = [(i * 5, i * 5 + 4) for i in range(n)]
        logits = rng.normal(0, 2.0, size=(n, TOTAL)).astype(np.float32)

        py_f = interpret(logits, locs, floor=0.36, risk_cut=0.86, temperature=0.85)
        rs_f = _RS.interpret_logits(logits.ravel().tolist(), locs, 0.36, 0.86, 0.85)
        rs_fb = _RS.interpret_logits_bytes(logits.tobytes(), locs, 0.36, 0.86, 0.85)
        self.assertEqual(rs_fb, rs_f)
        self.assertEqual(len(rs_f), len(py_f))
        for p, r in zip(py_f, rs_f):
            self.assertEqual((r[0], r[1], r[2]), (p.start, p.end, p.category))
            self.assertAlmostEqual(r[3], p.confidence, places=5)

        labels = ["O"] + [f"{pre}-{c}" for c in CATEGORIES[1:] for pre in ("B", "I")]
        parsed = _validate_labels(labels)
        cat_to_id = {c: i for i, c in enumerate(CATEGORIES)}
        rs_parsed = [(0 if pre == "O" else (1 if pre == "B" else 2), cat_to_id[cat]) for pre, cat in parsed]
        bio_logits = rng.normal(0, 2.0, size=(n, len(labels))).astype(np.float32)

        py_b = decode_bio_logits(bio_logits, locs, parsed, threshold=0.35, temperature=0.85)
        rs_b = _RS.decode_bio_logits(bio_logits.ravel().tolist(), locs, rs_parsed, 0.35, 0.85)
        rs_bb = _RS.decode_bio_logits_bytes(bio_logits.tobytes(), locs, rs_parsed, 0.35, 0.85)
        self.assertEqual(rs_bb, rs_b)
        self.assertEqual(len(rs_b), len(py_b))
        for p, r in zip(py_b, rs_b):
            self.assertEqual((r[0], r[1], r[2]), (p.start, p.end, p.category))
            self.assertAlmostEqual(r[3], p.confidence, places=5)

    def test_scan_high_precision_smoke(self):
        hits = _RS.scan_high_precision("Email alice@example.invalid and card 4111-1111-1111-1111.")
        cats = {h[2] for h in hits}
        self.assertIn("email", cats)
        self.assertIn("credit_card", cats)


if __name__ == "__main__":
    unittest.main()
