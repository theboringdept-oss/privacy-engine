"""Tests for deterministic detection rules, ReDoS budget, and opt-in regional packs."""

import time
import unittest

from privacy_engine import Policy, PrivacyEngine
from privacy_engine.regional.eu import valid_iban
from privacy_engine.regional.sg import valid_nric
from privacy_engine.regional.uk import valid_nhs
from privacy_engine.regional.us import valid_aba, valid_ssn


class TestRegionalChecksums(unittest.TestCase):
    def test_sg_nric_checksum(self):
        self.assertTrue(valid_nric("S", "1234567", "D"))
        self.assertFalse(valid_nric("S", "1234567", "A"))

    def test_us_ssn_and_aba(self):
        self.assertTrue(valid_ssn("123", "45", "6789"))
        self.assertFalse(valid_ssn("000", "45", "6789"))
        self.assertFalse(valid_ssn("666", "45", "6789"))
        self.assertFalse(valid_ssn("900", "45", "6789"))
        self.assertFalse(valid_ssn("123", "00", "6789"))
        self.assertFalse(valid_ssn("123", "45", "0000"))
        self.assertTrue(valid_aba("021000021"))
        self.assertFalse(valid_aba("021000022"))

    def test_uk_nhs_mod11(self):
        self.assertTrue(valid_nhs("9434765919"))
        self.assertFalse(valid_nhs("9434765918"))

    def test_eu_iban_mod97(self):
        self.assertTrue(valid_iban("DE89 3704 0044 0532 0130 00"))
        self.assertTrue(valid_iban("GB82 WEST 1234 5698 7654 32"))
        self.assertFalse(valid_iban("DE89 3704 0044 0532 0130 01"))


class TestGlobalAndRegionalRules(unittest.TestCase):
    def test_global_default_does_not_flag_bare_8_digit_id(self):
        eng = PrivacyEngine()
        self.assertEqual(eng.policy.regions, ())
        res = eng.protect("Reference order 81234567 confirmed.")
        self.assertTrue(res.allowed)
        self.assertIn("81234567", res.require())
        res.session.close()

    def test_regional_packs_detect_and_boost_valid_checksums(self):
        pol = Policy.preset("redact", regions=["sg", "us", "uk", "eu"])
        eng = PrivacyEngine(policy=pol)
        cases = [
            ("SG NRIC S1234567D", "national_id", 0.99),
            ("US ABA routing 021000021", "bank_account", 0.99),
            ("UK NINO AB 12 34 56 C", "national_id", 0.97),
            ("UK NHS 943 476 5919", "national_id", 0.95),
            ("IBAN DE89 3704 0044 0532 0130 00", "bank_account", 0.995),
        ]
        for text, cat, min_conf in cases:
            ents = eng.inspect(text)
            matched = [e for e in ents if e.category == cat and e.confidence >= min_conf]
            self.assertTrue(matched, f"Expected {cat}>={min_conf} in {text!r}, got {ents}")

    def test_credentials_ipv6_obfuscated_email_and_amounts(self):
        eng = PrivacyEngine(policy=Policy.preset("redact"))
        text = "\n".join([
            "Token: sk-abcdefghijklmnopqrstuv",
            "Host: 2001:db8::1",
            "Mail: alice [at] example [dot] org",
            "Paid 500 SGD to vendor",
            "PW is hunter2",
        ])
        res = eng.protect(text)
        self.assertTrue(res.allowed)
        out = res.require()
        for secret in ("sk-abcdefghijklmnopqrstuv", "2001:db8::1", "alice [at] example [dot] org", "500 SGD", "hunter2"):
            self.assertNotIn(secret, out)
        res.session.close()

    def test_honorific_preserved_and_name_masked(self):
        eng = PrivacyEngine(policy=Policy.preset("redact"))
        res = eng.protect("Please ask Dr. Priya Raman about the schedule.")
        self.assertTrue(res.allowed)
        out = res.require()
        self.assertIn("Dr.", out)
        self.assertNotIn("Priya Raman", out)
        res.session.close()

    def test_version_and_software_license_guards(self):
        eng_hp = PrivacyEngine(policy=Policy.preset("llm", rule_mode="high_precision"))
        clean = "Upgrade to version 3.14.2.1; licensed under the Apache License 2.0 and MIT License 1.0."
        res = eng_hp.protect(clean)
        self.assertTrue(res.allowed)
        self.assertEqual(res.require(), clean)
        res.session.close()

        pii = "Server 10.0.0.1 and IP: 203.0.113.10 with driver's license D1234567 and license number 884219."
        ents = eng_hp.inspect(pii)
        net = [e for e in ents if e.category == "network_address"]
        nid = [e for e in ents if e.category == "national_id"]
        self.assertEqual(len(net), 2, f"Expected 2 IPv4 hits, got {ents}")
        self.assertEqual(len(nid), 2, f"Expected 2 national_id license hits, got {ents}")

    def test_linear_time_redos_budget(self):
        eng = PrivacyEngine()
        adversarial = "a" * 2000 + " " * 2000 + "name " + " " * 2000 + "z" * 500
        t0 = time.perf_counter()
        _ = eng.inspect(adversarial)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0, f"Inspection took too long: {elapsed:.2f}s")


if __name__ == "__main__":
    unittest.main()
