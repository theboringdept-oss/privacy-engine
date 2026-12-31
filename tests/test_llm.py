"""Tests for LLMGuard chat/RAG/tool protection and StreamRestorer."""

import json
import random
import re
import unittest

from privacy_engine import LLMGuard, ProtectionError


class TestLLMGuardAndStreaming(unittest.TestCase):
    def test_chat_messages_consistent_pseudonyms_and_tool_calls(self):
        with LLMGuard() as guard:
            messages = [
                {"role": "system", "content": "You are an assistant for support@example.invalid."},
                {"role": "user", "content": "Hi, email alice@example.invalid please."},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Forwarding to alice@example.invalid."}],
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "send_email",
                                "arguments": json.dumps({"to": "alice@example.invalid", "priority": 1}),
                            },
                        }
                    ],
                },
            ]
            pm = guard.protect_messages(messages, protect_system=False)
            # System message untouched when protect_system=False
            self.assertIn("support@example.invalid", pm.messages[0]["content"])
            tok1 = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", pm.messages[1]["content"])[0]
            tok2 = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", pm.messages[2]["content"][0]["text"])[0]
            tool_args = json.loads(pm.messages[2]["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(tok1, tok2)
            self.assertEqual(tool_args["to"], tok1)
            self.assertEqual(tool_args["priority"], 1)

    def test_rag_chunks_and_tool_call_helper(self):
        with LLMGuard() as guard:
            chunks = guard.protect_chunks([
                "Owner: bob@example.invalid signed off.",
                "Notified bob@example.invalid afterwards.",
            ])
            t0 = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", chunks[0].require())[0]
            t1 = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", chunks[1].require())[0]
            self.assertEqual(t0, t1)

            tool_res = guard.protect_tool_call("lookup", {"email": "bob@example.invalid", "limit": 5})
            parsed = json.loads(tool_res.require())
            self.assertEqual(parsed["email"], t0)
            self.assertEqual(parsed["limit"], 5)

    def test_stream_restorer_handles_1char_3char_random_splits_and_new_pii(self):
        rng = random.Random(1234)
        for mode in ("1char", "3char", "random"):
            with LLMGuard() as guard:
                pm = guard.protect_messages([
                    {"role": "user", "content": "Name: Alice Tan. Email: alice@example.invalid."}
                ])
                toks = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", pm.messages[0]["content"])
                reply = (
                    f"Hello {toks[0]}! I sent an update to {toks[1]} "
                    f"(copy to {toks[1]}). Never leak rogue@example.invalid!"
                )
                if mode == "1char":
                    chunks = list(reply)
                elif mode == "3char":
                    chunks = [reply[i : i + 3] for i in range(0, len(reply), 3)]
                else:
                    chunks, pos = [], 0
                    while pos < len(reply):
                        step = rng.randint(1, 9)
                        chunks.append(reply[pos : pos + step])
                        pos += step

                out = "".join(guard.stream_restore(iter(chunks), receipt=pm.receipts[0]))
                self.assertIn("Alice Tan", out, f"Failed in {mode}")
                self.assertIn("alice@example.invalid", out, f"Failed in {mode}")
                self.assertEqual(out.count("alice@example.invalid"), 2, f"Failed in {mode}")
                self.assertNotIn("rogue@example.invalid", out, f"Failed in {mode}")
                self.assertNotIn("[[pe:", out, f"Failed in {mode}")

    def test_stream_restorer_rejects_spoofed_marker_and_reuse(self):
        with LLMGuard() as guard:
            pm = guard.protect_messages([{"role": "user", "content": "Email: alice@example.invalid"}])
            fake_tok = "[[pe:" + "0" * 32 + "]]"
            with self.assertRaises(ProtectionError):
                "".join(guard.stream_restore(iter([f"Hi {fake_tok}!"]), receipt=pm.receipts[0]))

            # Receipt already consumed — replay must fail!
            with self.assertRaises(ProtectionError):
                guard.restore_text("ok", receipt=pm.receipts[0])

    def test_stream_restorer_catches_split_new_email_across_chunks(self):
        with LLMGuard() as guard:
            pm = guard.protect_messages([{"role": "user", "content": "Email: alice@example.invalid"}])
            tok = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", pm.messages[0]["content"])[0]
            chunks = [f"Hi {tok}, also check leak", "@example", ".invalid please."]
            out = "".join(guard.stream_restore(iter(chunks), receipt=pm.receipts[0]))
            self.assertIn("alice@example.invalid", out)
            self.assertNotIn("leak@example.invalid", out)

    def test_llm_guard_model_forwarding_and_validation(self):
        from privacy_engine import ModelUnavailable, PrivacyEngine

        with LLMGuard(model="rules") as guard:
            pm = guard.protect_messages([{"role": "user", "content": "Email: alice@example.invalid"}])
            self.assertNotIn("alice@example.invalid", pm.messages[0]["content"])

        with self.assertRaises(ModelUnavailable):
            LLMGuard(model="nonexistent-model-for-test")

        with self.assertRaises(ValueError):
            LLMGuard(engine=PrivacyEngine(), model="base")


if __name__ == "__main__":
    unittest.main()
