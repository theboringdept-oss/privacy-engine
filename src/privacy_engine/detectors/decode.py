"""Decode native Tagger logits into Finding objects. No application policy."""

from __future__ import annotations

from ..taxonomy import CATEGORIES, ROLES
from ..types import Finding
from .features import LINK
from .heads import HEADS, TAGS


def softmax(x):
    import numpy as np

    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def logistic(x):
    import numpy as np

    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def readouts(logits):
    import numpy as np

    if not np.isfinite(logits).all() or logits.shape[-1] != sum(HEADS):
        raise ValueError("invalid neural outputs")
    cat, start, role, risk, links = np.split(logits, np.cumsum(HEADS)[:-1], axis=-1)
    return softmax(cat), logistic(start[..., 0]), softmax(role), logistic(risk[..., 0]), softmax(links)


def interpret(logits, loc, *, floor=0.36, risk_cut=0.72, temperature=1.0):
    import numpy as np

    if not loc:
        return []
    if logits.shape != (len(loc), sum(HEADS)):
        raise ValueError("invalid model length")
    if not np.isfinite(logits).all():
        raise ValueError("invalid neural outputs")
    from .._accel import get_rust

    rs = get_rust()
    if rs is not None:
        raw_hits = rs.interpret_logits_bytes(
            np.ascontiguousarray(logits, dtype=np.float32).tobytes(),
            list(loc),
            float(floor),
            float(risk_cut),
            float(temperature),
        )
        return [
            Finding(a, b, cat, conf, orig, role, risk, amb, None)
            for a, b, cat, conf, orig, role, risk, amb in raw_hits
        ]
    p, start, role, risk, links = readouts(logits)
    if temperature != 1:
        p = softmax(logits[:, :TAGS] / temperature)
    score = p.max(1)
    tags = p.argmax(1)
    unknown = (risk >= risk_cut) & ((tags == 0) | (score < floor))
    tags[score < floor] = 0
    tags[unknown] = CATEGORIES.index("unknown_sensitive")
    rank = role.argmax(1)
    cue = links.argmax(1)
    ambiguity = -(p * np.log(np.maximum(p, 1e-10))).sum(1) / np.log(TAGS)
    found = []
    left = 0

    def entity(i, j):
        k = CATEGORIES[tags[i]]
        h = int(cue[i])
        other = i + LINK[h]
        ref = loc[other] if 0 <= other < len(loc) and other != i and links[i, h] >= 0.6 else None
        conf = float(np.min(score[i:j]))
        if k == "unknown_sensitive":
            conf = min(conf, float(risk[i]))
        return Finding(
            loc[i][0],
            loc[j - 1][1],
            k,
            conf,
            "neural",
            ROLES[int(rank[i])],
            float(np.max(risk[i:j])),
            float(np.clip(ambiguity[i:j].max(), 0, 1)),
            ref,
        )

    for j in range(1, len(loc) + 1):
        if j == len(loc) or start[j] > 0.5 or tags[j] != tags[left]:
            if tags[left]:
                found.append(entity(left, j))
            left = j
    return found


def select_windows(windows, outputs, n):
    """Pick the reading with most surrounding context for each original token."""
    import numpy as np

    result = np.empty((n, sum(HEADS)), dtype=np.float32)
    score = np.full(n, -1, dtype=np.int32)
    for (i, j), out in zip(windows, outputs, strict=True):
        if out.shape != (j - i, sum(HEADS)):
            raise ValueError("invalid neural result")
        margin = np.minimum(np.arange(j - i), np.arange(j - i)[::-1])
        take = margin > score[i:j]
        result[i:j][take] = out[take]
        score[i:j][take] = margin[take]
    if (score < 0).any():
        raise ValueError("missing evidence")
    return result
