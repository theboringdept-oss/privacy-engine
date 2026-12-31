"""Tests for CLI one-shot, --preset, --reasons, and --worker framed protocol."""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import unittest

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


class TestCLI(unittest.TestCase):
    def _env(self):
        return {**os.environ, "PYTHONPATH": SRC_DIR, "PYTHONDONTWRITEBYTECODE": "1"}

    def test_one_shot_preset_and_reasons(self):
        p = subprocess.run(
            [sys.executable, "-B", "-m", "privacy_engine", "--preset", "llm"],
            input=b'"Email alice@example.invalid"',
            capture_output=True,
            env=self._env(),
            timeout=10,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        data = json.loads(p.stdout)
        self.assertTrue(data["allowed"])
        self.assertNotIn("alice@example.invalid", data["text"])

        bad = subprocess.run(
            [sys.executable, "-B", "-m", "privacy_engine", "--preset", "llm", "--model", "native", "--reasons"],
            input=b'"hello"',
            capture_output=True,
            env=self._env(),
            timeout=10,
        )
        self.assertEqual(bad.returncode, 3)
        self.assertEqual(json.loads(bad.stdout), {"allowed": False})
        self.assertIn(b"model_unavailable", bad.stderr)

    def test_worker_length_framed_protocol(self):
        req = b'"Reach bob@example.invalid"'
        frame = struct.pack(">I", len(req)) + req
        p = subprocess.run(
            [sys.executable, "-B", "-m", "privacy_engine", "--preset", "redact", "--worker"],
            input=frame,
            capture_output=True,
            env=self._env(),
            timeout=10,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        (size,) = struct.unpack(">I", p.stdout[:4])
        payload = json.loads(p.stdout[4 : 4 + size])
        self.assertTrue(payload["allowed"])
        self.assertEqual(payload["text"], "Reach [removed]")

    def test_verify_subcommand_json_table_and_fail_closed(self):
        pj = subprocess.run(
            [sys.executable, "-B", "-m", "privacy_engine", "verify", "--json"],
            capture_output=True,
            env=self._env(),
            timeout=15,
        )
        self.assertEqual(pj.returncode, 0, pj.stderr)
        report = json.loads(pj.stdout)
        self.assertTrue(report["passed"])
        self.assertEqual(report["leaked_count"], 0)
        self.assertTrue(report["restore_passed"])
        self.assertEqual(len(report["checks"]), 5)
        for row in report["checks"]:
            self.assertEqual(row["direct"], "LEAK", row)
            self.assertEqual(row["protected"], "CLEAN", row)

        pt = subprocess.run(
            [sys.executable, "-B", "-m", "privacy_engine", "verify"],
            capture_output=True,
            env=self._env(),
            timeout=15,
        )
        self.assertEqual(pt.returncode, 0, pt.stderr)
        self.assertIn(b"RESULT: PASSED", pt.stdout)

        bad = subprocess.run(
            [sys.executable, "-B", "-m", "privacy_engine", "verify", "--model", "nonexistent-model"],
            capture_output=True,
            env=self._env(),
            timeout=15,
        )
        self.assertEqual(bad.returncode, 3)
        self.assertIn(b"model_unavailable", bad.stderr)


if __name__ == "__main__":
    unittest.main()
