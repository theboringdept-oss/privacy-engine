"""Closed receiving contract and a synthetic in-memory test desk. No network implementation."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
from threading import Lock
from typing import Protocol

from .contracts import canonical, require

NOT_SENT = Enum("Dispatch", "NOT_SENT").NOT_SENT


@dataclass(frozen=True, slots=True, repr=False)
class Receipt:
    recipient: str
    ticket: str
    digest: str
    outcome: str


class Sink(Protocol):
    recipient: str

    def wrap(self, envelope: bytes) -> bytes:
        """Local, pure preparation only. May not send anything. Runs after the reservation.

        Return the envelope unchanged, or the exact wire bytes when the sink also
        defines ``unwrap(wire) -> bytes`` that returns the envelope byte for byte.
        """

    def receive(self, envelope: bytes) -> Receipt | Enum | None:
        """Exact bytes once. None or exception is uncertain. No internal retry."""

    def readback(self, ticket: str) -> Receipt | None:
        """Independent observation of the actual captured bytes AND enacted state."""


def envelope(recipient, ticket, body, *, path="/v1/action", method="POST"):
    return canonical(dict(method=method, path=path, to=recipient,
                          headers={"content-type":"application/json","ticket":ticket}, body=body))


def fingerprint(value):
    return sha256(value).hexdigest()


class MemorySink:
    """Synthetic, non-durable receiver. Retains synthetic bytes solely for assertions."""
    def __init__(self, recipient: str, enrolled):
        self.recipient = recipient
        self._tickets = frozenset(enrolled)
        self._lock = Lock()
        self.captured = {}
        self.queue = {}

    def wrap(self, envelope):
        return envelope

    def receive(self, envelope):
        msg = json.loads(envelope)
        ticket = msg["headers"]["ticket"]
        body = msg["body"]
        with self._lock:
            require(ticket in self._tickets and ticket not in self.captured)
            require(msg["to"] == self.recipient and msg["method"]=="POST" and msg["path"]=="/v1/action")
            require((set(body)=={"decision"} and type(body["decision"]) is bool) or
                    (set(body)=={"value"} and type(body["value"]) is str))
            self.captured[ticket] = envelope
            self.queue[ticket] = body
        return Receipt(self.recipient,ticket,fingerprint(envelope),fingerprint(canonical(body)))

    def readback(self, ticket):
        with self._lock:
            if ticket not in self.captured and ticket not in self.queue:
                return None
            if ticket not in self.queue or ticket not in self.captured:
                return Receipt(self.recipient,ticket,"","")
            return Receipt(self.recipient,ticket,fingerprint(self.captured[ticket]),
                           fingerprint(canonical(self.queue[ticket])))
