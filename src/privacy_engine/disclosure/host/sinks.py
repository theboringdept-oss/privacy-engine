"""Durable outbox sink. Local files only; a separate host dispatcher forwards entries."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import threading

from ..contracts import canonical, require
from ..transport import Receipt, fingerprint

_TICKET = re.compile(r"[a-f0-9]{32}")


class SpoolSink:
    """Transactional-outbox reference implementation of the ``Sink`` protocol.

    ``receive`` durably writes the exact envelope bytes to ``<directory>/<ticket>.json``
    with an exclusive link, so a ticket can be written at most once. The receipt
    digests are computed from the bytes actually persisted. ``readback`` reads the
    file independently. An identical repeat is idempotent. A different payload for
    an existing ticket is refused, which the gateway treats as uncertain and then as
    a disagreement on readback.

    What "enacted" means here: the entry is durably queued. The host's dispatcher
    must forward each entry once, using the ticket as the provider idempotency key,
    and call :meth:`mark_dispatched` only after the provider confirms. A provider
    receipt that is not readable back must be handled by the host's runbook.

    The sink performs no network I/O and holds no locks during a provider call, so
    gateway revocation is never blocked by a slow provider.
    """
    def __init__(self, recipient: str, directory, enrolled):
        self.recipient = recipient
        self.directory = Path(directory).absolute()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        tickets = frozenset(enrolled)
        require(all(type(t) is str and _TICKET.fullmatch(t) for t in tickets), "invalid_request")
        self._tickets = tickets
        self._lock = threading.Lock()

    def wrap(self, envelope: bytes) -> bytes:
        return envelope

    def _path(self, ticket, suffix=".json"):
        require(type(ticket) is str and _TICKET.fullmatch(ticket), "invalid_request")
        return self.directory / (ticket + suffix)

    def _validate(self, data):
        msg = json.loads(data)
        require(type(msg) is dict and set(msg) == {"method", "path", "to", "headers", "body"}, "recipient")
        require(msg["to"] == self.recipient and msg["method"] == "POST" and msg["path"] == "/v1/action", "recipient")
        ticket = msg["headers"]["ticket"]
        require(ticket in self._tickets, "recipient")
        body = msg["body"]
        require((set(body) == {"decision"} and type(body["decision"]) is bool) or
                (set(body) == {"value"} and type(body["value"]) is str), "recipient")
        require(canonical(msg) == data, "recipient")
        return ticket, body

    def receive(self, envelope: bytes):
        require(type(envelope) is bytes and len(envelope) <= 65536, "recipient")
        ticket, _ = self._validate(envelope)
        target = self._path(ticket)
        with self._lock:
            if target.exists():
                require(target.read_bytes() == envelope, "recipient")
                return self.readback(ticket)
            fd, name = tempfile.mkstemp(prefix=".spool-", dir=self.directory)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(envelope)
                    f.flush()
                    os.fsync(f.fileno())
                os.link(name, target)
            finally:
                os.unlink(name)
            dfd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        return self.readback(ticket)

    def readback(self, ticket: str):
        target = self._path(ticket)
        try:
            data = target.read_bytes()
        except FileNotFoundError:
            return None
        try:
            _, body = self._validate(data)
        except Exception:
            return Receipt(self.recipient, ticket, fingerprint(data), "")
        return Receipt(self.recipient, ticket, fingerprint(data), fingerprint(canonical(body)))

    # Dispatcher side ---------------------------------------------------------------

    def undispatched(self):
        """Tickets queued but not yet confirmed by the provider, oldest first."""
        entries = [p for p in self.directory.glob("*.json") if _TICKET.fullmatch(p.stem)]
        entries.sort(key=lambda p: p.stat().st_mtime)
        return [p.stem for p in entries if not self._path(p.stem, ".done").exists()]

    def payload(self, ticket: str) -> bytes:
        return self._path(ticket).read_bytes()

    def mark_dispatched(self, ticket: str, reference: str):
        """Record the provider's confirmation reference. Never deletes the entry."""
        require(type(reference) is str and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", reference), "invalid_request")
        require(self._path(ticket).exists(), "invalid_request")
        with open(self._path(ticket, ".done"), "x") as f:
            f.write(reference)
