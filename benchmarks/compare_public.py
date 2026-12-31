"""Public PII benchmark harness (rules, native ONNX, HF, GLiNER, Presidio).

Measures ALL of the following together so withholding cannot disguise weak detection:
  * Span exposure rate across all docs AND restricted to released docs only
  * Withhold rate
  * Clean-text / unmarked-character over-masking rate
  * Per-document CPU latency (p50 / p95) and one-time model load time

Requires optional datasets/packages (e.g. ``datasets``, ``presidio-analyzer``)
only for the selected modes.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time

from privacy_engine import Policy, PrivacyEngine
from privacy_engine.detectors import PresidioDetector


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4 * n)) / n) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def evaluate_engine(engine: PrivacyEngine, records: list[dict]) -> dict:
    """Evaluate ``engine`` on ``[{"text": str, "spans": [{"start": int, "end": int, "value": str, "label": str}]}]``."""
    times_ms = []
    withheld = 0
    total_spans = 0
    exposed_all = 0
    exposed_released = 0
    released_spans = 0
    docs_with_exposure = 0
    unmarked_chars = 0
    masked_outside_gold = 0

    for rec in records:
        text = rec["text"]
        spans = rec.get("spans", [])
        gold_mask = [False] * len(text)
        for sp in spans:
            for i in range(max(0, sp["start"]), min(len(text), sp["end"])):
                gold_mask[i] = True
        unmarked_chars += sum(1 for flag in gold_mask if not flag)

        t0 = time.process_time_ns()
        res = engine.protect(text)
        t1 = time.process_time_ns()
        times_ms.append((t1 - t0) / 1e6)

        total_spans += len(spans)
        if not res.allowed:
            withheld += 1
            continue
        output = res.require()
        res.session.close()

        doc_leaked = False
        for sp in spans:
            released_spans += 1
            val = sp.get("value") or text[sp["start"] : sp["end"]]
            if len(val) >= 2 and val in output:
                exposed_all += 1
                exposed_released += 1
                doc_leaked = True
        if doc_leaked:
            docs_with_exposure += 1

        # Approximate unmarked character alteration via untouched length delta from entities.
        for act in res.audit.actions:
            e = act.entity
            for i in range(max(0, e.start), min(len(text), e.end)):
                if not gold_mask[i]:
                    masked_outside_gold += 1

    ordered = sorted(times_ms)
    p50 = statistics.median(ordered) if ordered else 0.0
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else 0.0
    return {
        "docs": len(records),
        "withheld": withheld,
        "withhold_rate": round(withheld / max(1, len(records)), 4),
        "total_spans": total_spans,
        "exposed_all_rate": round(exposed_all / max(1, total_spans), 4),
        "exposed_all_ci95": [round(x, 4) for x in wilson(exposed_all, total_spans)],
        "exposed_released_rate": round(exposed_released / max(1, released_spans), 4),
        "exposed_released_ci95": [round(x, 4) for x in wilson(exposed_released, released_spans)],
        "docs_with_exposure_rate": round(docs_with_exposure / max(1, len(records)), 4),
        "masked_outside_gold_rate": round(masked_outside_gold / max(1, unmarked_chars), 4),
        "cpu_p50_ms": round(p50, 3),
        "cpu_p95_ms": round(p95, 3),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_jsonl", help="JSONL file with {text, spans} records")
    p.add_argument("--preset", choices=("llm", "redact", "strict"), default="llm")
    p.add_argument("--model", default="rules", help="'rules' or path to native ONNX export")
    p.add_argument("--with-presidio", action="store_true", help="Attach PresidioDetector plugin")
    args = p.parse_args(argv)

    records = [json.loads(line) for line in open(args.input_jsonl, encoding="utf-8") if line.strip()]
    t0 = time.process_time_ns()
    detectors = (PresidioDetector(),) if args.with_presidio else ()
    engine = PrivacyEngine(policy=Policy.preset(args.preset), model=args.model, detectors=detectors)
    load_ms = (time.process_time_ns() - t0) / 1e6

    result = evaluate_engine(engine, records)
    result["load_cpu_ms"] = round(load_ms, 2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
