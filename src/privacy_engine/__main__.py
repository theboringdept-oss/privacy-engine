"""Local stdin/stdout CLI adapter. Input values never belong in command arguments."""

from __future__ import annotations

import argparse
import sys

from .bridge import LIMIT, REFUSED, protect_once_reason, schema_from
from .detectors import ModelUnavailable
from .engine import PrivacyEngine
from .policy import Policy
from .types import InvalidPolicy

MODEL_HINT = "use --model rules for built-in rules, or configure PRIVACY_ENGINE_MODEL_DIR"


def _report(enabled, code):
    if enabled and code:
        sys.stderr.write("privacy-engine: " + code + "\n")
        sys.stderr.flush()


def worker(engine, schema, source, target, reasons=False):
    while True:
        header = source.read(4)
        if not header:
            return 0
        if len(header) != 4:
            _report(reasons, "invalid_frame")
            return 3
        size = int.from_bytes(header, "big")
        if not 0 < size <= LIMIT:
            _report(reasons, "invalid_frame")
            return 3
        data = source.read(size)
        if len(data) != size:
            _report(reasons, "invalid_frame")
            return 3
        result, code = protect_once_reason(engine, data, schema=schema, principal="local")
        _report(reasons, code and "refused:" + code)
        target.write(len(result).to_bytes(4, "big") + result)
        target.flush()
        del data, result


def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "verify":
        from .verify import main as verify_main

        return verify_main(raw_argv[1:])
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    policy_group = p.add_mutually_exclusive_group()
    policy_group.add_argument("--policy", help="Path to JSON or YAML policy file")
    policy_group.add_argument(
        "--preset",
        choices=("llm", "redact", "strict"),
        default="llm",
        help="Built-in policy preset when --policy is omitted (default: llm)",
    )
    p.add_argument(
        "--model",
        default="rules",
        help="Detector mode: 'rules' (default), 'native', a registered model name ('nano', 'mini', 'base', 'pro'; legacy aliases also supported), or path to exported ONNX model directory",
    )
    p.add_argument("--schema", help="Path to fixed JSON schema file")
    p.add_argument(
        "--worker",
        action="store_true",
        help="Read and write 4-byte length-framed JSON requests over stdin/stdout",
    )
    p.add_argument(
        "--reasons",
        action="store_true",
        help="Write one fixed, value-free reason code line to stderr on failure",
    )
    args = p.parse_args(argv)
    stage = "invalid_schema"
    try:
        schema = schema_from(args.schema) if args.schema is not None else None
        stage = "invalid_policy"
        policy = args.policy if args.policy is not None else Policy.preset(args.preset)
        engine = PrivacyEngine(policy, model=args.model)
        stage = "refused"
        if args.worker:
            return worker(engine, schema, sys.stdin.buffer, sys.stdout.buffer, args.reasons)
        result, code = protect_once_reason(
            engine, sys.stdin.buffer.read(LIMIT + 1), schema=schema, principal="local"
        )
        _report(args.reasons, code and "refused:" + code)
    except ModelUnavailable:
        _report(args.reasons, "model_unavailable (" + MODEL_HINT + ")")
        if args.worker:
            return 3
        result = REFUSED
    except Exception as e:
        _report(args.reasons, "invalid_policy" if isinstance(e, InvalidPolicy) else stage)
        if args.worker:
            return 3
        result = REFUSED
    sys.stdout.buffer.write(result + b"\n")
    return 0 if result != REFUSED else 3


if __name__ == "__main__":
    raise SystemExit(main())
