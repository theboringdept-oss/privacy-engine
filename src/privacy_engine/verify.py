"""Zero-API-key wire-level leak verification demo over a loopback mock upstream."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import re
import sys
import threading
from urllib.request import ProxyHandler, Request, build_opener

from .detectors import ModelUnavailable
from .llm import LLMGuard
from .policy import Policy
from .types import InvalidPolicy

_PLACEHOLDER_RE = re.compile(r"\[\[pe:[0-9a-z]+\]\]")

_PLANTED = (
    ("message.content (cued name)", "Alice Tan"),
    ("message.content (email)", "alice.tan@example.invalid"),
    ("tool_call.arguments (card)", "4111-1111-1111-1111"),
    ("tool_call.arguments (email)", "billing@meridian.invalid"),
    ("tool.output (api secret)", "pe_demo_0000_9876543210abcdef"),
)


def _sample_messages() -> list[dict]:
    return [
        {"role": "system", "content": "You are a concise support assistant."},
        {
            "role": "user",
            "content": "Name: Alice Tan. Please email updates to alice.tan@example.invalid.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_verify_1",
                    "type": "function",
                    "function": {
                        "name": "charge_invoice",
                        "arguments": json.dumps(
                            {
                                "card": "4111-1111-1111-1111",
                                "receipt_email": "billing@meridian.invalid",
                            }
                        ),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_verify_1",
            "content": "status=ok api_key=pe_demo_0000_9876543210abcdef",
        },
    ]


def _start_mock_server() -> tuple[HTTPServer, list[bytes], threading.Thread]:
    captured: list[bytes] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            captured.append(raw)
            user_text = ""
            try:
                parsed = json.loads(raw.decode("utf-8"))
                for msg in parsed.get("messages", []):
                    if msg.get("role") == "user" and isinstance(msg.get("content"), str):
                        user_text = msg["content"]
                        break
            except Exception:
                user_text = ""
            placeholders = _PLACEHOLDER_RE.findall(user_text)
            reply_content = "Reply sent to " + " ".join(placeholders) if placeholders else "OK"
            resp = json.dumps(
                {
                    "id": "chatcmpl_verify",
                    "object": "chat.completion",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": reply_content},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, captured, thread


def _post_json(port: int, payload: dict) -> dict:
    # Bypass HTTP(S)_PROXY env vars so loopback traffic always stays local.
    opener = build_opener(ProxyHandler({}))
    body = json.dumps(payload).encode("utf-8")
    req = Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_verify(
    *,
    model: str = "rules",
    preset: str = "llm",
    regions: tuple[str, ...] = (),
) -> dict:
    """Send synthetic chat + tool-call payloads direct vs. protected over 127.0.0.1."""
    policy = Policy.preset(preset, regions=list(regions))
    messages = _sample_messages()
    server, captured, thread = _start_mock_server()
    port = server.server_address[1]
    try:
        # 1. Direct (unprotected) request
        _post_json(port, {"model": "mock-llm", "messages": messages})
        direct_wire = captured[-1].decode("utf-8", errors="replace")

        # 2. Protected request via LLMGuard
        with LLMGuard(policy=policy, model=model) as guard:
            protected = guard.protect_messages(messages)
            reply_payload = _post_json(
                port, {"model": "mock-llm", "messages": protected.messages}
            )
            protected_wire = captured[-1].decode("utf-8", errors="replace")

            # 3. Check restore behavior (reversible email restores; card/secret never leak/restore)
            reply_text = reply_payload["choices"][0]["message"]["content"]
            restore_checked = preset == "llm" and bool(protected.receipts)
            if restore_checked:
                restored = guard.restore_text(reply_text, receipt=protected.receipts[0])
                restore_passed = (
                    "alice.tan@example.invalid" in restored
                    and "4111-1111-1111-1111" not in restored
                    and "pe_demo_0000_9876543210abcdef" not in restored
                )
            else:
                restore_passed = True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    checks = []
    leaked_count = 0
    for surface, planted in _PLANTED:
        direct_status = "LEAK" if planted in direct_wire else "CLEAN"
        protected_status = "LEAK" if planted in protected_wire else "CLEAN"
        if protected_status == "LEAK":
            leaked_count += 1
        checks.append(
            {
                "surface": surface,
                "value": planted,
                "direct": direct_status,
                "protected": protected_status,
            }
        )

    all_direct_leaked = all(c["direct"] == "LEAK" for c in checks)
    passed = all_direct_leaked and leaked_count == 0 and restore_passed
    return {
        "model": model,
        "preset": preset,
        "regions": list(regions),
        "checks": checks,
        "leaked_count": leaked_count,
        "restore_checked": restore_checked,
        "restore_passed": restore_passed,
        "passed": passed,
    }


def _print_table(report: dict) -> None:
    print(
        f"privacy-engine verify  model={report['model']}  "
        f"preset={report['preset']}  regions={','.join(report['regions']) or 'none'}"
    )
    print("-" * 82)
    print(f"{'Surface':<30} {'Synthetic Value':<32} {'Direct':<8} {'Protected'}")
    print("-" * 82)
    for row in report["checks"]:
        print(
            f"{row['surface']:<30} {row['value']:<32} {row['direct']:<8} {row['protected']}"
        )
    print("-" * 82)
    if report["restore_checked"]:
        status = "PASS" if report["restore_passed"] else "FAIL"
        print(f"Reversible reply restore (email restored; card/secret absent): {status}")
    verdict = "PASSED" if report["passed"] else "FAILED"
    print(f"RESULT: {verdict} ({report['leaked_count']} protected leak(s) out of {len(report['checks'])})")
    print("Note: synthetic loopback smoke test only; not a general recall guarantee.")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="privacy-engine verify",
        description="Run a zero-API-key loopback wire-level leak demo on synthetic chat + tool-call payloads.",
        allow_abbrev=False,
    )
    p.add_argument(
        "--model",
        default="rules",
        help="Detector mode: 'rules' (default), registered name ('nano', 'mini', 'base', 'pro'), or local model dir",
    )
    p.add_argument(
        "--preset",
        choices=("llm", "redact", "strict"),
        default="llm",
        help="Policy preset (default: llm)",
    )
    p.add_argument(
        "--regions",
        default="",
        help="Optional comma-separated regional packs (e.g. us,uk,eu,sg)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output",
    )
    args = p.parse_args(argv)
    regions = tuple(r.strip() for r in args.regions.split(",") if r.strip())
    try:
        report = run_verify(model=args.model, preset=args.preset, regions=regions)
    except ModelUnavailable as exc:
        sys.stderr.write(f"privacy-engine verify: model_unavailable ({exc})\n")
        return 3
    except InvalidPolicy as exc:
        sys.stderr.write(f"privacy-engine verify: invalid_policy ({exc})\n")
        return 3
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
    return 0 if report["passed"] else 1
