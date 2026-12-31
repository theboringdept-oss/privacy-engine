"""Feature extraction for native source-token-v1 Tagger ONNX detectors.

NumPy is imported lazily inside ``encode()`` so the core library runs with zero
third-party dependencies.
"""

from __future__ import annotations

import re
import zlib

VERSION = "source-token-v1"
TOK = re.compile(r"\w+|[^\w\s]")
DIG = re.compile(r"\d")
RUN = re.compile(r"\d{6,}")
LIMIT = 160
STRIDE = 128
GRAMS = 8
SHAPES = 28
WIDTH = 1 + GRAMS + SHAPES
LINK = tuple(range(-10, 11))
SYMBOLS = "@+:/-.,#$%()|_"


def split(s: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in TOK.finditer(s)]


def semantic_key(text: str) -> str:
    return RUN.sub("000000+", DIG.sub("0", text.casefold()))[:56]


def encode(s: str, spans=None):
    import numpy as np

    if spans is None:
        from .._accel import get_rust

        rs = get_rust()
        if rs is not None:
            _locs, raw, n, w = rs.encode_features_bytes(s)
            return np.frombuffer(raw, dtype=np.int64).reshape((n, w)).copy()
        spans = split(s)
    out = np.zeros((len(spans), WIDTH), np.int64)
    left = 0
    total = len(spans)
    column = 0
    for i, (a, b) in enumerate(spans):
        t = s[a:b]
        w = semantic_key(t)
        prev = s[left:a]
        left = b
        if "\n" in prev or "\r" in prev:
            column = 0
        else:
            column += int("\t" in prev or len(prev) > 1 or t == "|")
        word = zlib.crc32(w.encode()) & 0x7FFFFFFF
        wrapped = "<" + w + ">"
        g = [w[:1], w[:2], wrapped[:4], w[-1:], w[-2:], wrapped[-4:], wrapped[:5], wrapped[-5:]]
        grams = [1 + zlib.crc32(v.encode()) % 4095 for v in g]
        shape = [
            t.isalpha(),
            t.isdecimal(),
            t[0].isupper(),
            t.islower(),
            t.isupper(),
            t.istitle(),
            any(v.isdecimal() for v in t),
            any(v.isalpha() for v in t),
            not t.isalnum(),
            bool(prev),
            i == 0 or "\n" in prev or "\r" in prev,
            i == total - 1 or "\n" in s[b : b + 2],
            "\t" in prev or len(prev) > 1,
            t.startswith(("$", "£", "₹", "€", "¥")),
            not t.isascii(),
            min(column, 5),
            min(len(t), 24),
            min(len(prev), 6),
            len(t) == 1,
            len(t) == 2,
            len(t) == 4,
            len(t) >= 7,
            (SYMBOLS.find(t) + 1 if len(t) == 1 else 0),
            t in (":", "="),
            t in ("-", "/", "."),
            t in ("|", ";", "•"),
            t in ("@", "#"),
            int(t in ("[", "]", "{", "}")),
        ]
        out[i, :] = [word] + grams + shape
    return out


def windows(n: int, limit: int = LIMIT, stride: int = STRIDE) -> list[tuple[int, int]]:
    if n <= limit:
        return [(0, n)] if n else []
    intervals = [(i, i + limit) for i in range(0, n - limit + 1, stride)]
    if intervals[-1][1] != n:
        intervals.append((n - limit, n))
    return intervals
