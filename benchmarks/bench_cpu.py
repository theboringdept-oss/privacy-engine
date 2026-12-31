"""Zero-dependency CPU microbenchmark for privacy-engine 0.3.0a1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import random
import sys
from tempfile import TemporaryDirectory
import time

from privacy_engine import LLMGuard, PrivacyEngine
from privacy_engine.disclosure import ActionBudgetGate, ActionBudgetPolicy, Journal


def _quantile(samples: list[float], q: float) -> float:
    ordered = sorted(samples)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _stats(samples: list[float]) -> dict[str, float]:
    return {
        "p50": round(_quantile(samples, 0.50), 3),
        "p95": round(_quantile(samples, 0.95), 3),
        "p99": round(_quantile(samples, 0.99), 3),
        "max": round(max(samples), 3),
    }


def _make_text(target_len: int) -> str:
    prefix = "Reviewing routine project documentation and meeting notes. "
    tail = "Contact counter@example.invalid for updates."
    repeats = max(0, (target_len - len(tail)) // len(prefix))
    return (prefix * repeats + tail)[: max(len(tail), target_len)]


MULTI_FIELD_DOC = (
    "Name: Alice Tan\n"
    "Email: alice.tan@example.invalid\n"
    "Phone: +1 (415) 555-0192\n"
    "Address: 123 Market Street, Suite 400\n"
    "Account: ACCT-90012345\n"
    "Summary: Customer requested a routine status update on her order."
)


def run_benchmark(*, rounds: int = 120, warmups: int = 6, seed: int = 42) -> dict:
    rng = random.Random(seed)
    engine = PrivacyEngine()  # default global English rules + Policy.preset("llm")

    t64 = _make_text(64)
    t512 = _make_text(512)
    t2048 = _make_text(2048)

    with TemporaryDirectory() as tmp:
        bpolicy = ActionBudgetPolicy({
            "revision": 1,
            "max_calls": 1000,
            "max_labels": 10,
            "visibility": "calls",
            "audiences": {"desk": ["shared_log", "desk_team"]},
            "deny_together": [["ssn", "salary"]],
        })
        journal = Journal.create(Path(tmp) / "bench.sqlite", bpolicy)
        gate = ActionBudgetGate(bpolicy, journal)
        counter = {"n": 0}

        def stage_rules_64():
            r = engine.protect(t64)
            assert r.allowed
            r.session.close()

        def stage_rules_512():
            r = engine.protect(t512)
            assert r.allowed
            r.session.close()

        def stage_rules_2048():
            r = engine.protect(t2048)
            assert r.allowed
            r.session.close()

        def stage_multi_field():
            # Verifies the Pass-2 delimiter barrier produces 0% false egress holds.
            r = engine.protect(MULTI_FIELD_DOC)
            assert r.allowed, f"Unexpected hold: {r.audit.reason}"
            assert "alice.tan@example.invalid" not in r.require()
            r.session.close()

        def stage_llm_roundtrip():
            with LLMGuard(engine=PrivacyEngine(authorise=lambda c: True)) as g:
                pm = g.protect_messages([{"role": "user", "content": "Email alice@example.invalid please."}])
                token = pm.messages[0]["content"].split()[1]
                out = g.restore_text(f"Sent note to {token}.", receipt=pm.receipts[0])
                assert "alice@example.invalid" in out

        def stage_stream_restore():
            with LLMGuard(engine=PrivacyEngine(authorise=lambda c: True)) as g:
                pm = g.protect_messages([{"role": "user", "content": "Email alice@example.invalid please."}])
                token = pm.messages[0]["content"].split()[1]
                reply = f"Done! I contacted {token} right away."
                chunks = [reply[i : i + 5] for i in range(0, len(reply), 5)]
                out = "".join(g.stream_restore(iter(chunks), receipt=pm.receipts[0]))
                assert "alice@example.invalid" in out

        def stage_action_budget():
            counter["n"] += 1
            idx = counter["n"]
            val = gate.execute(
                tenant="bench",
                subject=f"subj_{idx}",
                recipient="desk",
                label="status_note",
                operation=f"op_{idx}",
                action_fn=lambda: True,
            )
            assert val is True

        stages = {
            "rules_64": stage_rules_64,
            "rules_512": stage_rules_512,
            "rules_2048": stage_rules_2048,
            "multi_field_doc": stage_multi_field,
            "llm_chat_roundtrip": stage_llm_roundtrip,
            "stream_restore": stage_stream_restore,
            "action_budget_gate": stage_action_budget,
        }

        for _ in range(warmups):
            for fn in stages.values():
                fn()

        cpu_ms: dict[str, list[float]] = {k: [] for k in stages}
        wall_ms: dict[str, list[float]] = {k: [] for k in stages}
        names = list(stages)
        for _ in range(rounds):
            rng.shuffle(names)
            for name in names:
                fn = stages[name]
                c0 = time.process_time_ns()
                w0 = time.perf_counter_ns()
                fn()
                w1 = time.perf_counter_ns()
                c1 = time.process_time_ns()
                cpu_ms[name].append((c1 - c0) / 1e6)
                wall_ms[name].append((w1 - w0) / 1e6)

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "rounds": rounds,
        "warmups": warmups,
        "stages": {
            k: {"cpu_ms": _stats(cpu_ms[k]), "wall_ms": _stats(wall_ms[k])}
            for k in stages
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=120)
    p.add_argument("--json", action="store_true", help="Emit JSON instead of a table")
    args = p.parse_args(argv)
    report = run_benchmark(rounds=args.rounds)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"privacy-engine CPU benchmark · Python {report['python']} · {report['rounds']} rounds")
    print(f"{'Stage':22s} | {'CPU p50':>9s} {'CPU p95':>9s} {'CPU p99':>9s} | {'Wall p50':>9s} {'Wall p99':>9s}")
    print("-" * 80)
    for stage, vals in report["stages"].items():
        c, w = vals["cpu_ms"], vals["wall_ms"]
        print(
            f"{stage:22s} | {c['p50']:7.2f}ms {c['p95']:7.2f}ms {c['p99']:7.2f}ms"
            f" | {w['p50']:7.2f}ms {w['p99']:7.2f}ms"
        )


if __name__ == "__main__":
    main()
