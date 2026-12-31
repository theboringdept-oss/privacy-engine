"""Authenticated, persistent grants and a non-regressing clock."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import hmac
import json
from pathlib import Path
import sqlite3
import threading
import time

from ..authority import Authority, Grant, Intent
from ..contracts import Hold, canonical, require
from ..evidence import Binding

_DDL = """
CREATE TABLE IF NOT EXISTS grants (
    tenant TEXT NOT NULL, operation TEXT NOT NULL, revision INTEGER NOT NULL,
    token BLOB NOT NULL, revoked INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant, operation)
);
CREATE TABLE IF NOT EXISTS clock (singleton INTEGER PRIMARY KEY CHECK(singleton=1), high REAL NOT NULL);
"""


def _grant_dict(grant):
    return {"intent": asdict(grant.intent), "revision": grant.revision,
            "policy_revision": grant.policy_revision, "valid_from": grant.valid_from,
            "expires": grant.expires, "sources": [asdict(b) for b in grant.sources],
            "ticket": grant.ticket}


def _grant_from(d):
    require(type(d) is dict and set(d) == {"intent", "revision", "policy_revision", "valid_from", "expires",
                                           "sources", "ticket"}, "authority")
    g = Grant(Intent(**d["intent"]), d["revision"], d["policy_revision"], d["valid_from"], d["expires"],
              tuple(Binding(**b) for b in d["sources"]), d["ticket"])
    g.validate()
    return g


class GrantSigner:
    """HMAC-SHA256 grant tokens. Keep the key in the host's key management system.

    The issuer (for example an approval service) holds the key and calls
    :meth:`issue`. The process that runs the gateway verifies with the same key.
    A token is bound to ``issuer`` so keys for different issuers cannot be mixed.
    """
    def __init__(self, key: bytes, issuer: str = "host"):
        require(type(key) is bytes and len(key) >= 32, "invalid_request")
        require(type(issuer) is str and 0 < len(issuer) <= 64, "invalid_request")
        self._key = hmac.new(key, b"privacy-engine/grant/v1/" + issuer.encode(), hashlib.sha256).digest()
        self._issuer = issuer

    def __reduce_ex__(self, protocol):
        raise TypeError("Signing key cannot be serialized")

    def issue(self, grant: Grant) -> bytes:
        require(type(grant) is Grant, "invalid_request")
        grant.validate()
        body = canonical({"issuer": self._issuer, "grant": _grant_dict(grant)})
        mac = hmac.new(self._key, body, hashlib.sha256).hexdigest().encode()
        return mac + b"." + body

    def verify(self, token: bytes) -> Grant:
        try:
            require(type(token) is bytes and len(token) <= 16384, "authority")
            mac, body = token.split(b".", 1)
            expected = hmac.new(self._key, body, hashlib.sha256).hexdigest().encode()
            require(hmac.compare_digest(mac, expected), "authority")
            data = json.loads(body)
            require(type(data) is dict and data.get("issuer") == self._issuer, "authority")
            return _grant_from(data["grant"])
        except Hold:
            raise
        except Exception:
            raise Hold("Disclosure withheld", "authority") from None


class GrantStore:
    """Durable grant, revocation and clock state for one :class:`Authority`.

    * Only tokens verified by the signer are accepted.
    * The revision high-water mark per operation survives restarts, so a revoked
      or superseded grant can never be replayed with an equal or lower revision.
    * :meth:`restore` rebuilds an Authority after a restart, including revocations.

    Source records are not stored here. Register them from their authoritative
    systems on start-up, after verifying them.
    """
    def __init__(self, path, signer: GrantSigner):
        require(type(signer) is GrantSigner, "invalid_request")
        self.path = Path(path).absolute()
        self._signer = signer
        self._lock = threading.Lock()
        with self._db() as db:
            db.executescript(_DDL)

    def _db(self):
        db = sqlite3.connect(self.path, timeout=3., isolation_level=None)
        db.execute("PRAGMA synchronous=FULL")
        return _Tx(db)

    def accept(self, authority: Authority, token: bytes) -> Grant:
        """Verify, persist, then apply. Persist first so a crash cannot lose a revocation."""
        require(type(authority) is Authority, "invalid_request")
        grant = self._signer.verify(token)
        key = grant.intent.tenant, grant.intent.operation
        with self._lock, authority.locked():
            with self._db() as db:
                row = db.execute("SELECT revision FROM grants WHERE tenant=? AND operation=?", key).fetchone()
                require(row is None or row[0] < grant.revision, "authority")
                db.execute("INSERT INTO grants VALUES (?,?,?,?,0) ON CONFLICT(tenant,operation) DO UPDATE SET "
                           "revision=excluded.revision, token=excluded.token, revoked=0",
                           (*key, grant.revision, token))
            # Committed before it takes effect in memory.
            authority.grant(grant)
        return grant

    def revoke(self, authority: Authority, tenant: str, operation: str):
        """Durable revocation. Recorded before the in-memory authority changes."""
        require(type(authority) is Authority, "invalid_request")
        with self._lock, authority.locked():
            with self._db() as db:
                n = db.execute("UPDATE grants SET revoked=1 WHERE tenant=? AND operation=?",
                               (tenant, operation)).rowcount
                require(n == 1, "authority")
            # Committed first: a crash here leaves the operation revoked after restore.
            authority.revoke(tenant, operation)

    def restore(self, authority: Authority) -> int:
        """Reload every stored grant into a fresh Authority. Returns the count."""
        require(type(authority) is Authority, "invalid_request")
        count = 0
        with self._lock, authority.locked(), self._db() as db:
            for tenant, operation, revision, token, revoked in db.execute("SELECT * FROM grants"):
                grant = self._signer.verify(bytes(token))
                require((grant.intent.tenant, grant.intent.operation, grant.revision) ==
                        (tenant, operation, revision), "authority")
                authority.grant(grant)
                if revoked:
                    authority.revoke(tenant, operation)
                count += 1
        return count

    def high_water(self):
        with self._db() as db:
            row = db.execute("SELECT high FROM clock WHERE singleton=1").fetchone()
            return None if row is None else row[0]

    def record_time(self, now):
        with self._db() as db:
            db.execute("INSERT INTO clock VALUES (1,?) ON CONFLICT(singleton) DO UPDATE SET "
                       "high=max(high, excluded.high)", (float(now),))


class _Tx:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.db.commit()
            else:
                self.db.rollback()
        finally:
            self.db.close()
        if exc_type is not None and issubclass(exc_type, sqlite3.Error):
            raise Hold("Grant store unavailable", "journal_unavailable") from None
        return False


class ProtectedClock:
    """Wall clock that never moves backwards, including across restarts.

    Pass an instance as ``Authority(clock=...)``. The persisted high-water mark is
    refreshed at most every ``persist_every`` seconds. If the system clock is behind
    the stored mark, time is held at the mark (grants can only expire, never revive).
    """
    def __init__(self, store: GrantStore, *, source=time.time, persist_every=5.0):
        self._store = store
        self._source = source
        self._every = float(persist_every)
        self._high = store.high_water() or 0.0
        self._saved = time.monotonic() - self._every
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            now = self._source()
            if now > self._high:
                self._high = now
            if time.monotonic() - self._saved >= self._every:
                self._store.record_time(self._high)
                self._saved = time.monotonic()
            return self._high
