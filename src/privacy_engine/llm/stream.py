"""Streaming pseudonym restorer that buffers split markers across chunk boundaries."""

from __future__ import annotations

import re

from ..engine import _GENERIC, _TOKEN, _barrier, _contains
from ..normalize import normalized
from ..session import Receipt, Session
from ..types import ProtectionError, Refuse, RestoreCheck, Source, name

_TOKEN_LEN = 39  # len("[[pe:") + 32 + len("]]")
_PARTIAL_START = re.compile(r"\[(?:\[(?:p(?:e(?::(?:[a-z0-9]{0,32}(?:\])?)?)?)?)?)?$", re.I)
_SENTENCE_BREAK = re.compile(r"[\n]|[.!?][ \t]+")


def _potential_marker_tail(text: str) -> int:
    """Return index where a possible incomplete ``[[pe:...]]`` marker begins, or ``len(text)``."""
    tail_start = max(0, len(text) - _TOKEN_LEN)
    tail = text[tail_start:]
    idx = tail.rfind("[")
    while idx >= 0:
        cand = tail[idx:]
        if _PARTIAL_START.match(cand):
            return tail_start + idx
        idx = tail.rfind("[", 0, idx)
    return len(text)


class StreamRestorer:
    """Safely restore issued session pseudonyms from a streaming LLM response.

    Consumes ``receipt`` immediately upon creation (single-use, fail-closed).
    Buffers incomplete ``[[pe:...]]`` markers across arbitrary chunk boundaries
    (including single-character streams) and checks/masks newly generated
    sensitive text before emitting each completed segment.
    """

    def __init__(
        self,
        engine,
        session: Session,
        receipt: Receipt,
        principal: str = "local",
        purpose: str = "display",
        *,
        references: str = "any",
        on_new_findings: str = "mask",
        allow_unreferenced: bool = True,
        buffer_chars: int = 256,
    ):
        if (
            type(session) is not Session
            or type(receipt) is not Receipt
            or engine._authorise is None
            or not name(purpose)
            or references not in ("ordered", "any")
            or on_new_findings not in ("refuse", "mask")
            or type(allow_unreferenced) is not bool
            or type(buffer_chars) is not int
            or buffer_chars < 0
        ):
            raise ProtectionError("Response not authorised")

        self._engine = engine
        self._session = session
        self._principal = principal
        self._purpose = purpose
        self._references = references
        self._on_new_findings = on_new_findings
        self._allow_unreferenced = allow_unreferenced
        self._buffer_chars = buffer_chars
        self._buf = ""
        self._closed = False
        self._seen_refs = 0

        with session._lock:
            try:
                session._check(engine._owner, principal)
                kind, allowed, _ = session._pending.pop(receipt)
                if kind != "text":
                    raise Refuse()
                self._allowed = tuple(allowed)
                self._issued = frozenset(allowed)
                self._order_iter = iter(self._allowed)
                rev = session._reverse
                cats = frozenset(rev[r][0] for r in self._issued if r in rev)
                if not cats <= engine.policy.restore or any(
                    rev[r][1] is None for r in self._issued if r in rev
                ):
                    raise Refuse()
                scope = RestoreCheck(principal, purpose, cats, len(self._issued))
                if engine._authorise(scope) is not True:
                    raise Refuse()
                session._check(engine._owner, principal)
            except Exception:
                self._closed = True
                raise ProtectionError("Response not authorised") from None

    def _check_and_restore_segment(self, segment: str) -> str:
        if not segment:
            return ""
        engine = self._engine
        session = self._session
        with session._lock:
            try:
                session._check(engine._owner, self._principal)
                refs = tuple(m.group() for m in _TOKEN.finditer(segment))
                for ref in refs:
                    if self._references == "any":
                        if ref not in self._issued:
                            raise Refuse()
                    else:
                        matched = False
                        for candidate in self._order_iter:
                            if candidate == ref:
                                matched = True
                                break
                        if not matched:
                            raise Refuse()
                plain = _TOKEN.sub(lambda m: _barrier(len(m.group())), segment)
                if _GENERIC.search(plain) or _has_reserved_marker(plain):
                    raise Refuse()
                if self._on_new_findings == "mask":
                    spans = [m.span() for m in _TOKEN.finditer(segment)]
                    segment = engine._mask_new_findings(segment, spans)
                    refs = tuple(m.group() for m in _TOKEN.finditer(segment))
                    plain = _TOKEN.sub(lambda m: _barrier(len(m.group())), segment)
                else:
                    for item in engine._detector._inspect(plain, Source(), policy=engine.policy):
                        if engine.policy.decide(item).action != "retain":
                            raise Refuse()
                rev = session._reverse
                earlier = [v for _, v in rev.values() if v is not None]
                if earlier and _contains(plain, earlier):
                    raise Refuse()
                self._seen_refs += len(refs)
                return _TOKEN.sub(lambda m: rev[m.group()][1], segment)
            except Exception:
                self._closed = True
                raise ProtectionError("Response not authorised") from None

    def feed(self, chunk: str) -> str:
        """Feed the next streamed text chunk and return any safe restored output."""
        if self._closed or type(chunk) is not str:
            raise ProtectionError("Response not authorised")
        if not chunk:
            return ""
        self._buf += chunk
        safe_end = _potential_marker_tail(self._buf)
        if safe_end == 0:
            return ""
        # Check for a sentence/newline break so new PII split across chunks is caught together.
        ready_end = safe_end
        if self._buffer_chars > 0 and safe_end < self._buffer_chars:
            matches = list(_SENTENCE_BREAK.finditer(self._buf, 0, safe_end))
            if not matches:
                return ""
            ready_end = matches[-1].end()
            # Ensure we never cut right inside a complete token (regex won't, token has no break).
        elif self._buffer_chars > 0:
            # Flush up to the last whitespace before safe_end if possible so words stay intact.
            ws = self._buf.rfind(" ", 0, safe_end)
            nl = self._buf.rfind("\n", 0, safe_end)
            cut = max(ws, nl)
            if cut > 0:
                ready_end = cut + 1
        head = self._buf[:ready_end]
        self._buf = self._buf[ready_end:]
        return self._check_and_restore_segment(head)

    def flush(self) -> str:
        """Flush buffered text at end-of-stream and validate final state."""
        if self._closed:
            raise ProtectionError("Response not authorised")
        rest = self._buf
        self._buf = ""
        try:
            out = self._check_and_restore_segment(rest)
            if not self._allow_unreferenced and self._seen_refs == 0:
                raise ProtectionError("Response not authorised")
            return out
        finally:
            self._closed = True


def _has_reserved_marker(plain: str) -> bool:
    from ..recognise import MARKER

    return bool(MARKER.search(normalized(plain)))
