"""RAG chunk masking (consistent cross-chunk pseudonyms) and schema-optional tool calls."""

import json

from privacy_engine import LLMGuard


def main():
    with LLMGuard() as guard:
        chunks = guard.protect_chunks([
            "Customer email: alice@example.invalid requested a callback.",
            "Follow-up sent to alice@example.invalid with ticket #99102.",
        ])
        c0, c1 = chunks[0].require(), chunks[1].require()
        print("RAG chunk 1:", c0)
        print("RAG chunk 2:", c1)

        tool_res = guard.protect_tool_call(
            "create_ticket",
            {
                "contact": "alice@example.invalid",
                "note": "Call back regarding billing.",
                "priority": 2,
                "nested": {"cc": "bob@example.invalid"},
            },
        )
        print("Protected tool call JSON:", json.loads(tool_res.require()))


if __name__ == "__main__":
    main()
