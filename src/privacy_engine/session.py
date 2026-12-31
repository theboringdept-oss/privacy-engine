"""Volatile, session-bound capabilities. Do not log, serialize or expose over a network."""

from __future__ import annotations
from collections import Counter
import secrets
import threading
import time
import hmac
from .types import Audit, Refuse, ProtectionError


class _Local:
    __slots__ = ()

    def __getstate__(self):
        raise TypeError("Local capability cannot be serialized")

    def __reduce_ex__(self, protocol):
        raise TypeError("Local capability cannot be serialized")


class Receipt(_Local):
    """A single-use local reference. No credentials belong in the payload."""

    __slots__ = ()


class Session(_Local):
    __slots__ = (
        "_owner",
        "_principal",
        "_expires",
        "_open",
        "_forward",
        "_reverse",
        "_pending",
        "_lock",
        "_limit",
        "_uses",
        "_key",
    )

    def __init__(self, owner, principal, ttl, limit):
        if type(principal) is not str or not 1 <= len(principal) <= 256 or not principal.strip():
            raise ProtectionError("A local principal is required")
        if (
            type(ttl) is not int
            or not 1 <= ttl <= 3600
            or type(limit) is not int
            or not 1 <= limit <= 128
        ):
            raise ProtectionError("Session limit outside bounds")
        self._owner = owner
        self._principal = principal
        self._expires = time.monotonic() + ttl
        self._lock = threading.RLock()
        self._open = True
        self._pending = {}
        self._forward = {}
        self._reverse = {}
        self._limit = limit
        self._uses = 0
        self._key = secrets.token_bytes(32)

    def close(self):
        with self._lock:
            self._open = False
            self._forward.clear()
            self._reverse.clear()
            self._pending.clear()
            self._principal = ""
            self._key = b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _check(self, owner, principal):
        if time.monotonic() >= self._expires:
            self.close()
        if (
            not self._open
            or self._owner is not owner
            or type(principal) is not str
            or self._principal != principal
        ):
            raise Refuse("session")


# A one-to-one alphabet choice only changes the display of a local reference.
_LETTERS = str.maketrans("0123456789abcdef", "bcdfghjkmnpqrstv")


class _Draft:
    """Keep staged values out of the session until the complete request passes."""

    def __init__(self, session, restore, markers="hex"):
        self.markers = markers
        self.session = session
        self.restore = restore
        self.forward = {}
        self.reverse = {}
        self.order = []
        self.actions = []
        self.approvals = []
        self.blocked = []
        self.kept = []
        self.size = 0
        self.units = 0

    def alias(self, k, text):
        # Irreversible references have no reverse map and need no saved literal.
        session = self.session
        identity = hmac.digest(session._key, k.encode("ascii") + b"\0" + text.encode("utf8"), "sha256")
        placeholder = self.forward.get(identity) or session._forward.get(identity)
        if not placeholder:
            if len(self.forward) + len(session._forward) >= 4096:
                raise Refuse("mapping_limit")
            token = secrets.token_hex(16)
            if self.markers == "letters":
                token = token.translate(_LETTERS)
            placeholder = "[[pe:" + token + "]]"
            if placeholder in self.reverse or placeholder in session._reverse:
                raise Refuse("collision")
            self.forward[identity] = placeholder
            self.reverse[placeholder] = (k, text if k in self.restore else None)
        self.order.append(placeholder)
        return placeholder

    def commit(self, kind, content):
        s = self.session
        if s._uses >= s._limit:
            raise Refuse("session_limit")
        # Exact-text consistency within this one session, including categories
        # for which no plaintext reverse entry is kept.
        s._forward.update(self.forward)
        s._reverse.update(self.reverse)
        capability = Receipt()
        s._pending[capability] = (kind, tuple(self.order), content)
        s._uses += 1
        return capability

    def audit(self, allowed, reason):
        return Audit(
            allowed,
            reason,
            tuple(sorted(Counter(v.action for v in self.actions).items())),
            tuple(self.actions),
        )


class Protected(_Local):
    __slots__ = ("_payload", "_session", "_request", "_audit")

    def __init__(self, text, session, request, audit):
        self._payload = text
        self._session = session
        self._request = request
        self._audit = audit

    @property
    def text(self):
        return self._payload

    @property
    def session(self):
        return self._session

    @property
    def request(self):
        return self._request

    @property
    def audit(self):
        return self._audit

    @property
    def allowed(self):
        return self._audit.allowed

    def require(self):
        if not self.allowed:
            raise ProtectionError("Payload withheld")
        return self._payload
