"""Layer 2: local comparison (0 outbound calls) vs minimal Boolean decision."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from privacy_engine import PrivacyEngine
from privacy_engine.disclosure import (
    Authority,
    Binding,
    DisclosurePolicy,
    Field,
    Grant,
    Intent,
    Journal,
    MemorySink,
)

POLICY = {
    "revision": 1,
    "max_calls": 3,
    "max_labels": 2,
    "visibility": "calls",
    "audiences": {"review_desk": ["desk_staff"]},
    "deny_together": [],
    "contracts": {
        "check_range_local": {
            "principal": "inspector",
            "purpose": "qc",
            "recipients": [],
            "output": "local",
            "recipe": "within",
            "label": "temp_check",
            "slots": [
                {"role": "measured", "issuer": "sensor", "kind": "integer", "path": ["tenths_c"]},
                {"role": "minimum", "issuer": "spec", "kind": "integer", "path": ["low"]},
                {"role": "maximum", "issuer": "spec", "kind": "integer", "path": ["high"]},
            ],
        },
        "notify_desk": {
            "principal": "inspector",
            "purpose": "qc",
            "recipients": ["review_desk"],
            "output": "decision",
            "recipe": "within",
            "label": "temp_check",
            "slots": [
                {"role": "measured", "issuer": "sensor", "kind": "integer", "path": ["tenths_c"]},
                {"role": "minimum", "issuer": "spec", "kind": "integer", "path": ["low"]},
                {"role": "maximum", "issuer": "spec", "kind": "integer", "path": ["high"]},
            ],
        },
    },
}


def main():
    engine = PrivacyEngine()
    dpolicy = DisclosurePolicy(POLICY)
    host = Authority(clock=lambda: 100)

    bindings = []
    for role, issuer, path, raw in (
        ("measured", "sensor", ("tenths_c",), b"82"),
        ("minimum", "spec", ("low",), b"20"),
        ("maximum", "spec", ("high",), b"80"),
    ):
        b = Binding("depot", "batch_7", issuer, "order_7", role, 1, role)
        host.register(Field(b, sha256(raw).hexdigest(), path, "integer"), raw)
        bindings.append(b)

    local_op = Intent("depot", "batch_7", "order_7", "inspector", "qc", "check_range_local", None, "op_local")
    remote_op = Intent("depot", "batch_7", "order_7", "inspector", "qc", "notify_desk", "review_desk", "op_remote")
    ticket = "ab" * 16
    host.grant(Grant(local_op, 1, 1, 90, 120, tuple(bindings)))
    host.grant(Grant(remote_op, 1, 1, 90, 120, tuple(bindings), ticket))
    desk = MemorySink("review_desk", [ticket])

    with TemporaryDirectory() as tmp:
        journal = Journal.create(Path(tmp) / "disclosure.sqlite", dpolicy)
        gate = engine.gateway(policy=dpolicy, authority=host, journal=journal, sink=desk)

        local_out = gate.use(gate.prepare(local_op))
        assert local_out.status == "local" and local_out.decision is False and not desk.captured
        print("Local check result:", local_out.status, local_out.decision, "(0 outbound calls)")

        remote_out = gate.use(gate.prepare(remote_op))
        assert remote_out.delivered and desk.queue == {ticket: {"decision": False}}
        print("Remote desk received:", desk.queue[ticket], "(raw temp 82 never sent)")


if __name__ == "__main__":
    main()
