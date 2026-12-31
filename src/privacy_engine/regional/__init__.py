"""Opt-in regional identifier packs with checksum validation."""

from __future__ import annotations

from .eu import european_union
from .sg import singapore
from .uk import united_kingdom
from .us import united_states

PACKS = {
    "sg": singapore,
    "us": united_states,
    "uk": united_kingdom,
    "eu": european_union,
}


def get_packs(names):
    return tuple(PACKS[name] for name in names)


__all__ = ["PACKS", "get_packs", "singapore", "united_states", "united_kingdom", "european_union"]
