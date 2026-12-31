"""Optional lazy loader for the native Rust accelerator (`_privacy_engine_rs`).

Set ``PRIVACY_ENGINE_NO_RUST=1`` to force pure-Python execution (useful for
parity tests and A/B benchmarking). Never raises on missing Rust wheel.
"""

from __future__ import annotations

import os

_MOD = None
_CHECKED = False


def get_rust():
    global _MOD, _CHECKED
    if os.environ.get("PRIVACY_ENGINE_NO_RUST", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    if not _CHECKED:
        _CHECKED = True
        try:
            import _privacy_engine_rs as mod  # type: ignore[import-not-found]

            _MOD = mod
        except ImportError:
            _MOD = None
    return _MOD
