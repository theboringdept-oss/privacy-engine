"""Tests for offset-mapped Unicode normalisation."""

import unittest

from privacy_engine import PrivacyEngine, normalize
from privacy_engine.types import Refuse


class TestNormalize(unittest.TestCase):
    def test_ascii_fast_path_is_identity(self):
        view = normalize("Hello alice@example.invalid!")
        self.assertTrue(view.is_identity)
        self.assertEqual(view.text, "Hello alice@example.invalid!")
        self.assertEqual(view.to_original(6, 27), (6, 27))

    def test_ligature_expansion_maps_back_to_original_span(self):
        orig = "o\ufb01ce mail alice@example.invalid"
        view = normalize(orig)
        self.assertFalse(view.is_identity)
        self.assertIn("fice", view.text)
        email_idx = view.text.index("alice@example.invalid")
        oa, ob = view.to_original(email_idx, email_idx + len("alice@example.invalid"))
        self.assertEqual(orig[oa:ob], "alice@example.invalid")

        eng = PrivacyEngine()
        res = eng.protect(orig)
        self.assertTrue(res.allowed)
        out = res.require()
        self.assertIn("o\ufb01ce", out)
        self.assertNotIn("alice@example.invalid", out)
        res.session.close()

    def test_fraction_and_trademark_allowed_and_mapped(self):
        orig = "Acme\u2122 holds \u00bd share for bob@example.invalid"
        view = normalize(orig)
        self.assertIn("TM", view.text)
        self.assertIn("1⁄2" if "⁄" in view.text else "1/2", view.text)
        eng = PrivacyEngine()
        res = eng.protect(orig)
        self.assertTrue(res.allowed)
        self.assertIn("Acme\u2122", res.require())
        self.assertIn("\u00bd", res.require())
        self.assertNotIn("bob@example.invalid", res.require())
        res.session.close()

    def test_combining_accent_maps_full_base_plus_mark(self):
        orig = "Cafe\u0301 contact alice@example.invalid"
        view = normalize(orig)
        self.assertEqual(view.to_original(0, 4), (0, 5))
        eng = PrivacyEngine()
        res = eng.protect(orig)
        self.assertTrue(res.allowed)
        self.assertIn("Cafe\u0301", res.require())
        self.assertNotIn("alice@example.invalid", res.require())
        res.session.close()

    def test_emoji_zwj_sequence_preserved(self):
        orig = "Family \U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466 email: test@example.invalid"
        eng = PrivacyEngine()
        res = eng.protect(orig)
        self.assertTrue(res.allowed)
        out = res.require()
        self.assertIn("\U0001f468\u200d\U0001f469\u200d\U0001f467\u200d\U0001f466", out)
        self.assertNotIn("test@example.invalid", out)
        res.session.close()

    def test_devanagari_text_allowed(self):
        orig = "\u0928\u092e\u0938\u094d\u0924\u0947 email: dev@example.invalid"
        view = normalize(orig)
        self.assertTrue(view.text)
        eng = PrivacyEngine()
        res = eng.protect(orig)
        self.assertTrue(res.allowed)
        self.assertNotIn("dev@example.invalid", res.require())
        res.session.close()

    def test_controls_and_bidi_overrides_refused(self):
        for bad in (
            "abc\x00def",
            "abc\x07def",
            "abc\x7fdef",
            "abc\u202edef",
            "abc\u2066def",
            "abc\u200edef",
            "abc\u2028def",
            "abc\u061cdef",
        ):
            with self.assertRaises(Refuse):
                normalize(bad)


if __name__ == "__main__":
    unittest.main()
