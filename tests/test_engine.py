"""Tests for core PrivacyEngine security kernel, barrier fix, presets, and restore."""

import json
import unittest

from privacy_engine import Policy, PrivacyEngine, ProtectionError
from privacy_engine.types import Finding, InvalidPolicy, Source


class TestEngineSecurityAndErgonomics(unittest.TestCase):
    def test_multi_field_document_no_false_egress_hold(self):
        eng = PrivacyEngine(policy=Policy.preset("llm"))
        doc = "\n".join([
            "Name: Alice Tan",
            "Email: alice.tan@example.invalid",
            "Phone: +1 (415) 555-0192",
            "Address: 123 Market Street, Suite 400",
            "Account: ACCT-90012345",
            "Notes: Routine follow-up completed cleanly.",
        ])
        res = eng.protect(doc)
        self.assertTrue(res.allowed, f"Unexpected hold: {res.audit.reason}")
        out = res.require()
        for raw in ("Alice Tan", "alice.tan@example.invalid", "415) 555-0192", "123 Market Street", "ACCT-90012345"):
            self.assertNotIn(raw, out)
        self.assertIn("Routine follow-up", out)
        res.session.close()

    def test_cross_field_echo_still_blocked(self):
        eng = PrivacyEngine(policy=Policy.preset("redact"))
        # Second field echoes masked email verbatim inside plain text detected differently
        res = eng.protect_dict({"email": "alice@example.invalid", "note": "Keep alice@example.invalid hidden."})
        # Both are caught by email detector, so both removed cleanly.
        self.assertTrue(res.allowed)
        self.assertNotIn("alice@example.invalid", res.require())
        res.session.close()

        # Deliberate detector that catches only first occurrence triggers cross-field echo block!
        called = {"n": 0}
        def partial(text):
            if "SECRETVAL" in text and called["n"] == 0:
                called["n"] += 1
                idx = text.index("SECRETVAL")
                yield Finding(idx, idx + 9, "custom_tok", 1.0)
        pol = Policy.preset("redact", custom=["custom_tok"], privacy_policy={**Policy.preset("redact").rules, "custom_tok": "remove"})
        eng2 = PrivacyEngine(policy=pol, recognisers=[partial])
        res2 = eng2.protect_dict({"a": "SECRETVAL", "b": "echoed SECRETVAL here"})
        self.assertFalse(res2.allowed)
        self.assertEqual(res2.audit.reason, "egress")

    def test_cross_turn_remembered_name_and_part(self):
        eng = PrivacyEngine(policy=Policy.preset("llm"))
        with eng.session(principal="user") as s:
            r1 = eng.protect("My name is Ada Quill.", session=s, principal="user")
            self.assertTrue(r1.allowed)
            self.assertNotIn("Ada Quill", r1.require())
            r2 = eng.protect("Please tell Ada about the update.", session=s, principal="user")
            self.assertTrue(r2.allowed)
            self.assertNotIn("Ada", r2.require())

    def test_conflict_policy_most_specific_vs_withhold_never_weakens_withhold(self):
        def overlap_pair(text):
            if "ACME_MIX" in text:
                i = text.index("ACME_MIX")
                yield Finding(i, i + 8, "person", 0.8)
                yield Finding(i, i + 8, "organisation", 0.9)

        # most_specific keeps masking without withholding when both are pseudonymise/remove
        llm_pol = Policy.preset("llm")
        eng_llm = PrivacyEngine(policy=llm_pol, recognisers=[overlap_pair])
        res_llm = eng_llm.protect("Review ACME_MIX today.")
        self.assertTrue(res_llm.allowed)
        self.assertNotIn("ACME_MIX", res_llm.require())
        self.assertEqual(res_llm.audit.actions[0].entity.category, "organisation")
        res_llm.session.close()

        # strict policy collapses overlap to unknown_sensitive -> withhold
        strict_pol = Policy.preset("strict")
        eng_strict = PrivacyEngine(policy=strict_pol, recognisers=[overlap_pair])
        res_strict = eng_strict.protect("Review ACME_MIX today.")
        self.assertFalse(res_strict.allowed)
        self.assertEqual(res_strict.audit.reason, "policy")

        # Never weaken a withhold category even when conflict_policy == "most_specific"
        custom_rules = {**Policy.preset("llm").rules, "organisation": "withhold"}
        mixed_pol = Policy.parse({
            "privacy_policy": custom_rules,
            "restore": ["person"],
            "conflict_policy": "most_specific",
        })
        eng_mixed = PrivacyEngine(policy=mixed_pol, recognisers=[overlap_pair])
        res_mixed = eng_mixed.protect("Review ACME_MIX today.")
        self.assertFalse(res_mixed.allowed)
        self.assertEqual(res_mixed.audit.reason, "policy")

    def test_explicit_policy_map_stays_fail_closed_for_omitted_categories(self):
        pol = Policy.parse({"privacy_policy": {"email": "remove"}})
        self.assertEqual(pol.rules["person"], "withhold")
        self.assertEqual(pol.rules["unknown_sensitive"], "withhold")

    def test_protect_dict_and_strict_schema_rejection(self):
        eng = PrivacyEngine()
        data = {
            "user": "alice@example.invalid",
            "count": 3,
            "nested": [{"note": "ok", "ip": "192.0.2.10"}],
        }
        res = eng.protect_dict(data)
        self.assertTrue(res.allowed)
        parsed = json.loads(res.require())
        self.assertEqual(parsed["count"], 3)
        self.assertNotIn("alice@example.invalid", parsed["user"])
        self.assertEqual(parsed["nested"][0]["ip"], "[removed]")
        res.session.close()

        strict_eng = PrivacyEngine(policy=Policy.preset("strict", require_schema=True))
        r_denied = strict_eng.protect_dict({"a": "hello"})
        self.assertFalse(r_denied.allowed)
        self.assertEqual(r_denied.audit.reason, "schema")

    def test_restore_modes(self):
        eng = PrivacyEngine(policy=Policy.preset("llm"), authorise=lambda c: c.purpose == "view")
        with eng.session(principal="u") as s:
            r = eng.protect("Name: Alice Tan, Email: alice@example.invalid", session=s, principal="u")
            masked = r.require()
            import re
            toks = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", masked)
            self.assertEqual(len(toks), 2)

            # Strict ordered rejects reversed tokens and consumes receipt
            with self.assertRaises(ProtectionError):
                eng.restore(f"{toks[1]} then {toks[0]}", session=s, request=r.request, principal="u", purpose="view")

            # references='any' accepts reversed + repeated + masks new PII
            r2 = eng.protect("Name: Alice Tan, Email: alice@example.invalid", session=s, principal="u")
            toks2 = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", r2.require())
            restored = eng.restore(
                f"To {toks2[1]}, from {toks2[0]} ({toks2[1]}), cc: rogue@example.invalid",
                session=s,
                request=r2.request,
                principal="u",
                purpose="view",
                references="any",
                on_new_findings="mask",
            )
            self.assertIn("alice@example.invalid", restored)
            self.assertIn("Alice Tan", restored)
            self.assertNotIn("rogue@example.invalid", restored)

            # allow_unreferenced=True allows reply containing zero markers
            r3 = eng.protect("Just a plain message.", session=s, principal="u")
            out3 = eng.restore(
                "No sensitive tokens needed here.",
                session=s,
                request=r3.request,
                principal="u",
                purpose="view",
                allow_unreferenced=True,
            )
            self.assertEqual(out3, "No sensitive tokens needed here.")

    def test_invalid_device_raises(self):
        with self.assertRaises(InvalidPolicy):
            PrivacyEngine(device="cuda")

    def test_rule_mode_auto_switches_to_high_precision_with_neural_detector(self):
        # Clean business prose that triggers prose heuristics ("Contact support", "with Project Alpha")
        clean = "Contact support with Project Alpha updates for Tuesday's Cloud Launch."
        eng_rules = PrivacyEngine()
        res_rules = eng_rules.protect(clean)
        self.assertTrue(res_rules.allowed)
        # Rules-only mode runs full heuristics, which may mask prose phrases.
        eng_rules_hp = PrivacyEngine(policy=Policy.preset("llm", rule_mode="high_precision"))
        res_hp = eng_rules_hp.protect(clean)
        self.assertTrue(res_hp.allowed)
        self.assertEqual(res_hp.require(), clean)
        res_hp.session.close()
        res_rules.session.close()

        # Under rule_mode="auto", attaching a neural-origin detector switches to high_precision.
        class StubNeural:
            name = "stub-neural"
            origin = "neural"

            def __call__(self, text):
                return []

        eng_neural = PrivacyEngine(detectors=[StubNeural()])
        res_neural = eng_neural.protect(clean)
        self.assertTrue(res_neural.allowed)
        self.assertEqual(res_neural.require(), clean)
        res_neural.session.close()

        # Structured high-precision rule (email) still fires alongside neural detector.
        res_email = eng_neural.protect("Email alice@example.invalid about Project Alpha.")
        self.assertTrue(res_email.allowed)
        self.assertNotIn("alice@example.invalid", res_email.require())
        self.assertIn("Project Alpha", res_email.require())
        res_email.session.close()

    def test_intra_field_propagation_short_values_and_cue_suffixes(self):
        eng = PrivacyEngine(policy=Policy.preset("llm"))
        # 1. Repeated identifier within a single field is masked in both places.
        r1 = eng.protect("Employee ID: Xu-42444. Verify Xu-42444.")
        self.assertTrue(r1.allowed, f"Unexpected hold: {r1.audit.reason}")
        self.assertNotIn("Xu-42444", r1.require())
        r1.session.close()

        # 2. Short/punctuation values and substrings inside larger words do not false-hold.
        r2 = eng.protect("Name: Ian. Check financial report.")
        self.assertTrue(r2.allowed, f"Unexpected hold: {r2.audit.reason}")
        self.assertIn("financial", r2.require())
        r2.session.close()

        r3 = eng.protect("Age: 5. Release 2025.")
        self.assertTrue(r3.allowed, f"Unexpected hold: {r3.audit.reason}")
        self.assertIn("2025", r3.require())
        r3.session.close()

        # 3. Cue suffixes and honorifics do not trigger Pass-2 egress holds.
        for doc in (
            "Postal code: 287669",
            "National ID number: S1234567D",
            "Dear Miss Alice Tan",
        ):
            r = eng.protect(doc)
            self.assertTrue(r.allowed, f"Unexpected hold for {doc!r}: {r.audit.reason}")
            r.session.close()


if __name__ == "__main__":
    unittest.main()
