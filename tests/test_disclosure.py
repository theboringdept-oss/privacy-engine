"""Tests for Layer 2 ActionBudgetGate, Gateway, Journal v2, and multi-process races."""

from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from privacy_engine import PrivacyEngine
from privacy_engine.disclosure import (
    ActionBudgetGate,
    ActionBudgetPolicy,
    ActionNotSent,
    Authority,
    Binding,
    DisclosurePolicy,
    Field,
    Grant,
    Hold,
    Intent,
    Journal,
    MemorySink,
)

SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")


class TestActionBudgetGate(unittest.TestCase):
    def _policy(self, *, visibility="calls"):
        return ActionBudgetPolicy({
            "revision": 1,
            "max_calls": 2,
            "max_labels": 2,
            "visibility": visibility,
            "audiences": {
                "crm": ["shared_pool", "crm_ops"],
                "billing": ["shared_pool", "billing_ops"],
                "isolated": ["isolated_ops"],
            },
            "deny_together": [["bank_details", "home_address"]],
        })

    def test_shared_pool_budget_and_deny_together(self):
        policy = self._policy()
        with TemporaryDirectory() as tmp:
            j = Journal.create(Path(tmp) / "b.sqlite", policy)
            gate = ActionBudgetGate(policy, j)

            res1 = gate.execute(
                tenant="t1", subject="s1", recipient="crm", label="home_address",
                operation="op1", action_fn=lambda: "ok1",
            )
            self.assertEqual(res1, "ok1")

            # Shared pool blocks forbidden combination
            with self.assertRaises(Hold) as ctx:
                gate.execute(
                    tenant="t1", subject="s1", recipient="billing", label="bank_details",
                    operation="op2", action_fn=lambda: "nope",
                )
            self.assertEqual(ctx.exception.reason, "budget")

            # Isolated audience is unaffected
            res_iso = gate.execute(
                tenant="t1", subject="s1", recipient="isolated", label="bank_details",
                operation="op3", action_fn=lambda: "iso_ok",
            )
            self.assertEqual(res_iso, "iso_ok")

            # Call cap enforced on shared pool
            gate.execute(
                tenant="t1", subject="s1", recipient="billing", label="name",
                operation="op4", action_fn=lambda: "ok2",
            )
            with self.assertRaises(Hold) as ctx2:
                gate.execute(
                    tenant="t1", subject="s1", recipient="crm", label="name",
                    operation="op5", action_fn=lambda: "over_cap",
                )
            self.assertEqual(ctx2.exception.reason, "budget")

    def test_uncertain_exception_keeps_charge_and_action_not_sent_frees_retry(self):
        policy = self._policy()
        with TemporaryDirectory() as tmp:
            j = Journal.create(Path(tmp) / "b.sqlite", policy)
            gate = ActionBudgetGate(policy, j)

            # ActionNotSent marks unsent and allows retry with same op and ticket
            with self.assertRaises(ActionNotSent):
                gate.execute(
                    tenant="t1", subject="s1", recipient="crm", label="name",
                    operation="op_retry", ticket="aa" * 16,
                    action_fn=lambda: (_ for _ in ()).throw(ActionNotSent("local error")),
                )
            self.assertEqual(j.status("t1", "op_retry"), "unsent")
            out = gate.execute(
                tenant="t1", subject="s1", recipient="crm", label="name",
                operation="op_retry", ticket="aa" * 16,
                action_fn=lambda: "retried_ok",
            )
            self.assertEqual(out, "retried_ok")
            self.assertEqual(j.attempts("t1", "op_retry"), 1)

            # Unknown exception marks uncertain and preserves charge
            with self.assertRaises(RuntimeError):
                gate.execute(
                    tenant="t1", subject="s1", recipient="crm", label="name",
                    operation="op_boom",
                    action_fn=lambda: (_ for _ in ()).throw(RuntimeError("network drop")),
                )
            self.assertEqual(j.status("t1", "op_boom"), "uncertain")

    def test_scheduled_visibility_blocks_outbound_actions(self):
        policy = self._policy(visibility="scheduled")
        with TemporaryDirectory() as tmp:
            j = Journal.create(Path(tmp) / "b.sqlite", policy)
            gate = ActionBudgetGate(policy, j)
            with self.assertRaises(Hold) as ctx:
                gate.execute(
                    tenant="t1", subject="s1", recipient="crm", label="name",
                    operation="op1", action_fn=lambda: "nope",
                )
            self.assertEqual(ctx.exception.reason, "policy")

    def test_advance_reprojects_history_and_carries_pending(self):
        v1 = ActionBudgetPolicy({
            "revision": 1,
            "max_calls": 2,
            "max_labels": 2,
            "visibility": "calls",
            "audiences": {
                "api_a": ["obs_a"],
                "api_b": ["obs_b"],
            },
            "deny_together": [["bank_details", "home_address"]],
        })
        v2 = ActionBudgetPolicy({
            "revision": 2,
            "max_calls": 2,
            "max_labels": 2,
            "visibility": "calls",
            "audiences": {
                "api_a": ["obs_a", "merged_pool"],
                "api_b": ["obs_b", "merged_pool"],
            },
            "deny_together": [["bank_details", "home_address"]],
        })
        with TemporaryDirectory() as tmp:
            j = Journal.create(Path(tmp) / "adv.sqlite", v1)
            gate1 = ActionBudgetGate(v1, j)
            gate1.execute(
                tenant="t1", subject="s1", recipient="api_a", label="home_address",
                operation="op1", action_fn=lambda: "ok",
            )
            j.advance(v1, v2)
            gate2 = ActionBudgetGate(v2, j)
            # Retroactively linked through merged_pool -> deny_together blocks op2!
            with self.assertRaises(Hold) as ctx:
                gate2.execute(
                    tenant="t1", subject="s1", recipient="api_b", label="bank_details",
                    operation="op2", action_fn=lambda: "nope",
                )
            self.assertEqual(ctx.exception.reason, "budget")

            # Also verify carry_pending=True works on ActionBudgetPolicy without contracts
            with self.assertRaises(RuntimeError):
                gate2.execute(
                    tenant="t1", subject="s2", recipient="api_a", label="name",
                    operation="op_unc",
                    action_fn=lambda: (_ for _ in ()).throw(RuntimeError("lost reply")),
                )
            v3 = ActionBudgetPolicy({
                "revision": 3,
                "max_calls": 3,
                "max_labels": 2,
                "visibility": "calls",
                "audiences": {
                    "api_a": ["obs_a", "merged_pool"],
                    "api_b": ["obs_b", "merged_pool"],
                },
                "deny_together": [["bank_details", "home_address"]],
            })
            j.advance(v2, v3, carry_pending=True)
            self.assertEqual(j.status("t1", "op_unc"), "uncertain")


class TestGatewayAndProcessRaces(unittest.TestCase):
    def test_gateway_local_and_remote_and_quarantine(self):
        dpolicy = DisclosurePolicy({
            "revision": 1,
            "max_calls": 3,
            "max_labels": 2,
            "visibility": "calls",
            "audiences": {"desk": ["shared", "desk_team"]},
            "deny_together": [],
            "contracts": {
                "eq_local": {
                    "principal": "p", "purpose": "check", "recipients": [],
                    "output": "local", "recipe": "equal", "label": "cmp",
                    "slots": [
                        {"role": "a", "issuer": "i1", "kind": "integer", "path": ["v"]},
                        {"role": "b", "issuer": "i2", "kind": "integer", "path": ["v"]},
                    ],
                },
                "eq_remote": {
                    "principal": "p", "purpose": "check", "recipients": ["desk"],
                    "output": "decision", "recipe": "equal", "label": "cmp",
                    "slots": [
                        {"role": "a", "issuer": "i1", "kind": "integer", "path": ["v"]},
                        {"role": "b", "issuer": "i2", "kind": "integer", "path": ["v"]},
                    ],
                },
            },
        })
        eng = PrivacyEngine()
        auth = Authority(clock=lambda: 100)
        b1 = Binding("t", "s", "i1", "o", "r1", 1, "a")
        b2 = Binding("t", "s", "i2", "o", "r2", 1, "b")
        auth.register(Field(b1, sha256(b"42").hexdigest(), ("v",), "integer"), b"42")
        auth.register(Field(b2, sha256(b"42").hexdigest(), ("v",), "integer"), b"42")
        local_i = Intent("t", "s", "o", "p", "check", "eq_local", None, "op_l")
        remote_i = Intent("t", "s", "o", "p", "check", "eq_remote", "desk", "op_r")
        ticket = "12" * 16
        auth.grant(Grant(local_i, 1, 1, 90, 110, (b1, b2)))
        auth.grant(Grant(remote_i, 1, 1, 90, 110, (b1, b2), ticket))
        sink = MemorySink("desk", [ticket])

        with TemporaryDirectory() as tmp:
            j = Journal.create(Path(tmp) / "g.sqlite", dpolicy)
            gate = eng.gateway(policy=dpolicy, authority=auth, journal=j, sink=sink)
            out_l = gate.use(gate.prepare(local_i))
            self.assertEqual((out_l.status, out_l.decision), ("local", True))
            self.assertFalse(sink.captured)

            out_r = gate.use(gate.prepare(remote_i))
            self.assertTrue(out_r.delivered)
            self.assertEqual(sink.queue[ticket], {"decision": True})

    def test_multiprocess_shared_budget_race_allows_exactly_one(self):
        policy = ActionBudgetPolicy({
            "revision": 1,
            "max_calls": 1,
            "max_labels": 1,
            "visibility": "calls",
            "audiences": {
                "api_a": ["common_obs"],
                "api_b": ["common_obs"],
            },
        })
        worker_code = """
import sys
from privacy_engine.disclosure import ActionBudgetGate, ActionBudgetPolicy, Hold, Journal
path, ident, recipient, op = sys.argv[1:5]
pol = ActionBudgetPolicy({
    "revision": 1, "max_calls": 1, "max_labels": 1, "visibility": "calls",
    "audiences": {"api_a": ["common_obs"], "api_b": ["common_obs"]},
})
j = Journal(path, ident)
gate = ActionBudgetGate(pol, j)
try:
    gate.execute(tenant="t", subject="subj", recipient=recipient, label="l", operation=op, action_fn=lambda: "OK")
    print("ALLOW")
except Hold:
    print("HOLD")
"""
        env = {**os.environ, "PYTHONPATH": SRC_DIR, "PYTHONDONTWRITEBYTECODE": "1"}
        with TemporaryDirectory() as tmp:
            jpath = Path(tmp) / "race.sqlite"
            j = Journal.create(jpath, policy)
            p1 = subprocess.Popen(
                [sys.executable, "-B", "-c", worker_code, str(jpath), j.identity, "api_a", "op_a"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-B", "-c", worker_code, str(jpath), j.identity, "api_b", "op_b"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
            )
            o1, e1 = p1.communicate(timeout=15)
            o2, e2 = p2.communicate(timeout=15)
            self.assertEqual(p1.returncode, 0, e1)
            self.assertEqual(p2.returncode, 0, e2)
            results = sorted([o1.strip(), o2.strip()])
            self.assertEqual(results, ["ALLOW", "HOLD"])


if __name__ == "__main__":
    unittest.main()
