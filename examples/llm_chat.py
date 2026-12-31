"""Multi-turn LLM chat protection, reordered/repeated restore, and streaming restore."""

import re

from privacy_engine import LLMGuard


def main():
    with LLMGuard() as guard:
        messages = [
            {"role": "system", "content": "You are a concise support assistant."},
            {
                "role": "user",
                "content": "My name is Alice Tan and my email is alice.tan@example.invalid.",
            },
        ]
        protected = guard.protect_messages(messages)
        user_masked = protected.messages[1]["content"]
        tokens = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", user_masked)
        assert len(tokens) == 2, f"Expected 2 tokens, got: {user_masked}"

        # Simulate an LLM reordering and repeating pseudonyms in its reply.
        llm_reply = f"Got it! I emailed {tokens[1]} and noted your name as {tokens[0]} ({tokens[1]})."
        restored = guard.restore_text(llm_reply, receipt=protected.receipts[0])
        print("Masked prompt:", user_masked)
        print("Restored reply:", restored)

        # Simulate streaming 3-character chunks cutting right across markers.
        protected2 = guard.protect_messages([
            {"role": "user", "content": "Reach me at bob@example.invalid."}
        ])
        tok = re.findall(r"\[\[pe:[a-f0-9]{32}\]\]", protected2.messages[0]["content"])[0]
        stream_reply = f"Sure — sending confirmation to {tok} now!"
        chunks = [stream_reply[i : i + 3] for i in range(0, len(stream_reply), 3)]
        streamed = "".join(guard.stream_restore(iter(chunks), receipt=protected2.receipts[0]))
        print("Stream restored:", streamed)


if __name__ == "__main__":
    main()
