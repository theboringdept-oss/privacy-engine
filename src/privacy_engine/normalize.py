"""Offset-mapped Unicode normalisation.

Every character in the normalised view maps back to a half-open code-point
interval ``(start, end)`` in the original input string, so ligatures (``ﬁ``),
fractions (``½``), trademarks (``™``), decomposed accents (``e\\u0301``),
Devanagari marks, and emoji ZWJ sequences can be scanned without refusing
ordinary text or losing exact redaction offsets.

Control characters (C0/C1 except tab/CR/LF), line/paragraph separators
(``U+2028``, ``U+2029``), and bidirectional override/isolate controls are still
refused fail-closed.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from .types import Refuse

MAX_CHARS = 32768

_ASCII_CTRL = re.compile(r"[\0-\x08\x0b\x0c\x0e-\x1f\x7f]")
_JOINERS = frozenset("\u200c\u200d\ufe0e\ufe0f")
_BIDI_CTRL = frozenset(
    "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)
_DASHES = frozenset("–—−‐‑")


@dataclass(frozen=True, slots=True, repr=False)
class NormalizedView:
    """Normalised text paired with exact original code-point span mapping."""

    original: str
    text: str
    _starts: tuple[int, ...] | None = None
    _ends: tuple[int, ...] | None = None

    @property
    def is_identity(self) -> bool:
        return self._starts is None

    def to_original(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open span in ``self.text`` back to ``self.original``."""
        if self._starts is None or self._ends is None:
            return start, end
        if start < 0 or end <= start or end > len(self._starts):
            raise Refuse("invalid_span")
        return self._starts[start], self._ends[end - 1]

    def to_original_point(self, idx: int) -> int:
        if self._starts is None:
            return idx
        if idx < 0 or idx >= len(self._starts):
            return len(self.original)
        return self._starts[idx]

    def original_to_norm_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open span in ``self.original`` to ``self.text``."""
        if self._starts is None or self._ends is None:
            return start, end
        n = len(self._starts)
        a = None
        b = None
        for i in range(n):
            if self._ends[i] > start and self._starts[i] < end:
                if a is None:
                    a = i
                b = i + 1
        if a is None or b is None:
            raise Refuse("invalid_span")
        return a, b


def normalize(text: str, *, max_chars: int = MAX_CHARS) -> NormalizedView:
    """Return an offset-mapped normalised view of ``text``."""
    if type(text) is not str or len(text) > max_chars:
        raise Refuse("unsupported_text")
    if text.isascii():
        if _ASCII_CTRL.search(text):
            raise Refuse("controls")
        return NormalizedView(text, text, None, None)

    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    identity = True

    for idx, ch in enumerate(text):
        if ch in "\t\r\n":
            out.append(ch)
            starts.append(idx)
            ends.append(idx + 1)
            continue

        if ch in _BIDI_CTRL or ch in ("\u2028", "\u2029"):
            raise Refuse("controls")

        cat = unicodedata.category(ch)
        if cat[0] == "M" or ch in _JOINERS:
            if not out:
                raise Refuse("unsupported_normalisation")
            # Attach combining marks / ZWJ / variation selectors to the base span.
            ends[-1] = idx + 1
            identity = False
            # Keep ZWJ sequences intact when attached to symbols/emoji so
            # downstream callers keep safe boundaries; fold letters cleanly.
            if unicodedata.category(text[starts[-1]])[0] == "S":
                out.append(ch)
                starts.append(starts[-1])
                ends.append(idx + 1)
            continue

        if cat[0] == "C":
            raise Refuse("controls")

        norm = unicodedata.normalize("NFKC", ch)
        if not norm:
            raise Refuse("unsupported_normalisation")

        expanded: list[str] = []
        for piece in norm:
            pcat = unicodedata.category(piece)
            if pcat[0] == "C":
                raise Refuse("controls")
            if pcat[0] == "M":
                # Drop trailing combining marks from NFKC decomposition while
                # keeping the base char mapped to the original code point.
                continue
            if piece.isdecimal():
                piece = str(unicodedata.decimal(piece))
            elif piece in _DASHES:
                piece = "-"
            expanded.append(piece)

        if not expanded:
            # Degenerate mark-only expansion: attach to previous span if any.
            if not out:
                raise Refuse("unsupported_normalisation")
            ends[-1] = idx + 1
            identity = False
            continue

        if len(expanded) != 1 or expanded[0] != ch:
            identity = False
        for piece in expanded:
            out.append(piece)
            starts.append(idx)
            ends.append(idx + 1)

    norm_text = "".join(out)
    if identity and norm_text == text:
        return NormalizedView(text, text, None, None)
    return NormalizedView(text, norm_text, tuple(starts), tuple(ends))


def normalized(text: str) -> str:
    """Return the normalised string view (without offset map)."""
    return normalize(text).text
