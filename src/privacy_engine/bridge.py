"""Transport-neutral one-shot local adapter. No persistence, sessions, or network."""

from __future__ import annotations

import json
from pathlib import Path
import re

from .types import ProtectionError

LIMIT = 131072
REFUSED = b'{"allowed":false}'


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate field")
        result[k] = v
    return result


def _unsupported(_):
    raise ValueError("nonfinite or inexact number")


def decode(data: bytes):
    """UTF-8 JSON. Exact decimals and identifiers must be sent as strings."""
    if type(data) is bytes and 0 < len(data) <= LIMIT:
        try:
            return json.loads(
                data.decode("utf-8"),
                object_pairs_hook=_unique,
                parse_constant=_unsupported,
                parse_float=_unsupported,
            )
        except Exception:
            pass
    raise ProtectionError("Unsupported request")


def schema_from(path):
    try:
        with Path(path).open("rb") as stream:
            value = decode(stream.read(LIMIT + 1))
        if type(value) in (dict, list):
            return value
    except Exception:
        pass
    raise ProtectionError("Unsupported schema")


def protect_once(engine, raw: bytes, *, schema=None, principal="local"):
    """Use the caller's fixed schema or accept a single JSON string."""
    return protect_once_reason(engine, raw, schema=schema, principal=principal)[0]


def _code(reason):
    if type(reason) is str and re.fullmatch(r"[a-z_]{1,40}", reason):
        return reason
    return "refused"


def protect_once_reason(engine, raw: bytes, *, schema=None, principal="local"):
    """As protect_once, plus a fixed value-free reason code (None when allowed)."""
    protected = None
    try:
        try:
            data = decode(raw)
        except Exception:
            return REFUSED, "unsupported_request"
        if schema is None:
            if type(data) is not str:
                return REFUSED, "schema"
            protected = engine.protect(data, principal=principal)
        else:
            protected = engine.protect_json(data, schema=schema, principal=principal)
        if not protected.allowed:
            return REFUSED, _code(protected.audit.reason)
        text = protected.require()
        return json.dumps(
            {"allowed": True, "text": text}, ensure_ascii=True, separators=(",", ":")
        ).encode(), None
    except Exception:
        return REFUSED, "refused"
    finally:
        if protected is not None and protected.session is not None:
            protected.session.close()
