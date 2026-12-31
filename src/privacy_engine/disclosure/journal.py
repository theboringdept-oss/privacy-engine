"""Transactional local disclosure accounting. No user text or source payloads.

Journal format 2 (0.2.0a2):

* The database stores only a keyed check of the journal identity, never the
  identity itself. The identity stays with the host, separately from the file.
* Envelope and outcome fingerprints are stored as HMAC values keyed by the
  identity, so a copied database cannot be brute-forced for small value spaces
  such as amounts, dates or Booleans.
* A reservation records its owner and a lease. Reconciliation never races a
  live delivery.
* A disagreement quarantines the affected tenant and recipient (and any recipient
  sharing an observer) instead of disabling the whole journal. A trusted
  administrator acknowledges an incident without deleting any history.
* Replaced ``unsent`` rows move to an ``attempt`` table instead of being deleted.
* A monotonic ``sequence`` counter supports rollback detection by the host.

Format 1 journals from 0.2.0a1 are refused with ``journal_identity``.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import tempfile
import time

from .contracts import ActionBudgetPolicy, DisclosurePolicy, Hold, canonical, require

FORMAT = 2


@dataclass(frozen=True, slots=True, repr=False)
class Reservation:
    tenant: str
    operation: str
    subject: str
    recipient: str
    label: str
    ticket: str
    digest: str
    outcome: str
    generation: int
    policy: str


@dataclass(frozen=True, slots=True, repr=False)
class SealedReservation(Reservation):
    """A reservation whose digest and outcome are keyed journal values."""


@dataclass(frozen=True, slots=True, repr=False)
class Lease:
    state: str
    owner: str
    expires: float


# Receipts are facts about exposure. Deleting an old operation would reopen its budget.
_COLUMNS = """
    tenant TEXT NOT NULL, operation TEXT NOT NULL, subject TEXT NOT NULL,
    recipient TEXT NOT NULL, label TEXT NOT NULL, ticket TEXT NOT NULL,
    digest TEXT NOT NULL, outcome TEXT NOT NULL, generation INTEGER NOT NULL,
    policy TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('reserved','uncertain','unsent','settled','disabled')),
    owner TEXT NOT NULL, lease REAL NOT NULL"""
_DDL = f"""
CREATE TABLE meta (
    singleton INTEGER PRIMARY KEY CHECK(singleton=1),
    format INTEGER NOT NULL, identity_check TEXT NOT NULL, revision INTEGER NOT NULL,
    fingerprint TEXT NOT NULL, mapping TEXT NOT NULL, sequence INTEGER NOT NULL
);
CREATE TABLE delivery ({_COLUMNS}, UNIQUE(ticket), PRIMARY KEY (tenant,operation));
CREATE INDEX audience_history ON delivery(tenant,subject,recipient,state);
CREATE TABLE attempt ({_COLUMNS}, replaced REAL NOT NULL);
CREATE TABLE quarantine (
    tenant TEXT NOT NULL, recipient TEXT NOT NULL, operation TEXT NOT NULL,
    reason TEXT NOT NULL, opened REAL NOT NULL, PRIMARY KEY (tenant,recipient,operation)
);
CREATE TABLE incident (
    tenant TEXT NOT NULL, recipient TEXT NOT NULL, operation TEXT NOT NULL,
    reason TEXT NOT NULL, opened REAL NOT NULL, acknowledged REAL NOT NULL, note TEXT NOT NULL
);
"""
_DELIVERY = [f.name for f in fields(Reservation)] + ["state", "owner", "lease"]
_NOTE = re.compile(r"[A-Za-z0-9 _.:/#-]{1,128}")


def _derive(identity, purpose):
    return hmac.new(identity.encode("utf-8"), b"privacy-engine/journal/v2/" + purpose,
                    hashlib.sha256).digest()


class Journal:
    """Always open an existing journal using an independently retained database identity.

    ``min_sequence`` lets the host refuse a restored copy older than the last sequence
    it recorded (rollback detection). Read :meth:`sequence` after each operation and
    keep the high-water mark outside the database.
    """
    def __init__(self, path, identity, *, min_sequence=None):
        require(type(identity) is str and 16 <= len(identity) <= 128, "journal_identity")
        require(min_sequence is None or (type(min_sequence) is int and min_sequence >= 0), "invalid_request")
        self.path = Path(path).absolute()
        self.identity = identity
        self._check = hmac.new(_derive(identity, b"identity"), b"check", hashlib.sha256).hexdigest()
        self._key = _derive(identity, b"values")
        with self._transaction(write=False) as db:
            m = self._meta(db)
            require(min_sequence is None or m["sequence"] >= min_sequence, "journal_identity")

    def __reduce_ex__(self, protocol):
        raise TypeError("Journal identity cannot be serialized")

    @classmethod
    def create(cls, path, policy):
        """One explicit bootstrap. No implicit reset on an absent store.

        The file is built under a temporary name, synchronised, then published with
        an exclusive link so a failure never leaves a partial journal at ``path``.
        Persist the returned ``identity`` before relying on the journal.
        """
        require(isinstance(policy, (DisclosurePolicy, ActionBudgetPolicy)), "invalid_request")
        path = Path(path).absolute()
        tmp = None
        try:
            require(not path.exists(), "journal_identity")
            identity = secrets.token_hex(16)
            check = hmac.new(_derive(identity, b"identity"), b"check", hashlib.sha256).hexdigest()
            fd, name = tempfile.mkstemp(prefix=".journal-", dir=path.parent)
            os.close(fd)
            os.chmod(name, 0o600)
            tmp = Path(name)
            db = sqlite3.connect(tmp.as_uri()+"?mode=rw",uri=True,isolation_level=None)
            try:
                db.execute("PRAGMA synchronous=FULL")
                db.executescript("BEGIN IMMEDIATE;"+_DDL)
                db.execute("INSERT INTO meta VALUES(1,?,?,?,?,?,0)",
                           (FORMAT,check,policy.revision,policy.fingerprint,canonical(dict(policy.audiences))))
                db.commit()
            finally:
                db.close()
            with open(tmp, "rb+") as f:
                os.fsync(f.fileno())
            os.link(tmp, path)  # fails if path exists: never overwrite a journal
            tmp.unlink()
            tmp = None
            try:
                dfd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(dfd)
                finally:
                    os.close(dfd)
            except OSError:
                pass
            return cls(path,identity)
        except (sqlite3.Error,OSError):
            pass
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
        raise Hold("Cannot initialise private journal", "journal_unavailable")

    @contextmanager
    def _transaction(self, *, write=True):
        try:
            require(self.path.is_file() and not self.path.is_symlink(), "journal_unavailable")
            db = sqlite3.connect(self.path.as_uri()+"?mode=rw",uri=True,timeout=3.,isolation_level=None)
            try:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA synchronous=FULL")
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
                if write:
                    db.execute("UPDATE meta SET sequence=sequence+1 WHERE singleton=1")
                db.commit()
            finally:
                db.close()  # closes and rolls back an unfinished transaction
            return
        except (sqlite3.Error, OSError):
            pass
        raise Hold("Required history unavailable", "journal_unavailable")

    def _meta(self, db, policy=None):
        try:
            m = db.execute("SELECT * FROM meta WHERE singleton=1").fetchone()
            require(m is not None and m["format"] == FORMAT, "journal_identity")
            require(hmac.compare_digest(m["identity_check"], self._check), "journal_identity")
        except (sqlite3.Error, IndexError):
            raise Hold("Disclosure withheld", "journal_identity") from None
        if policy is not None:
            require((m["revision"],m["fingerprint"])==(policy.revision,policy.fingerprint), "journal_policy")
        return m

    # Keyed values -------------------------------------------------------------------

    def _seal_value(self, value):
        return hmac.new(self._key, str(value).encode("utf-8"), hashlib.sha256).hexdigest()

    def seal(self, reservation):
        """Return the stored form of a reservation. Idempotent."""
        require(isinstance(reservation, Reservation), "invalid_request")
        if type(reservation) is SealedReservation:
            return reservation
        values = {f.name: getattr(reservation, f.name) for f in fields(Reservation)}
        values["digest"] = self._seal_value(values["digest"])
        values["outcome"] = self._seal_value(values["outcome"])
        return SealedReservation(**values)

    def matches(self, reservation, receipt):
        """Compare a delivery receipt with a reservation without storing plain digests."""
        r = self.seal(reservation)
        return (type(getattr(receipt, "digest", None)) is str and type(getattr(receipt, "outcome", None)) is str
                and getattr(receipt, "recipient", None) == r.recipient and getattr(receipt, "ticket", None) == r.ticket
                and hmac.compare_digest(self._seal_value(receipt.digest), r.digest)
                and hmac.compare_digest(self._seal_value(receipt.outcome), r.outcome))

    # Administration ------------------------------------------------------------------

    def sequence(self):
        """Monotonic write counter for host-side rollback detection."""
        with self._transaction(write=False) as db:
            return self._meta(db)["sequence"]

    def advance(self, previous, current, *, carry_pending=False):
        """Trusted administrative transition. Preserve existing observer memberships.

        By default no reservation may be pending. With ``carry_pending`` a pending
        operation may remain only if its recipient's audience is unchanged and its
        label still denotes the same contract.
        """
        require(isinstance(previous, (DisclosurePolicy, ActionBudgetPolicy))
                and type(previous) is type(current) and current.revision > previous.revision,
                "invalid_request")
        with self._transaction() as db:
            m = self._meta(db,previous)
            old_map = json.loads(m["mapping"])
            pending = db.execute("SELECT recipient,label FROM delivery WHERE state IN ('reserved','uncertain')").fetchall()
            if not carry_pending:
                require(not pending, "pending")
            for row in pending:
                r = row["recipient"]
                require(r in current.audiences and r in old_map
                        and set(old_map[r]) == set(current.audiences[r]), "pending")
                if type(current) is DisclosurePolicy or current.contracts:
                    require(row["label"] in {c.label for c in current.contracts.values()}, "pending")
            for endpoint, old in old_map.items():
                require(endpoint in current.audiences and set(old) <= set(current.audiences[endpoint]), "policy")
            # Changing which operation a historical label denotes requires a reviewed migration.
            for key, contract in previous.contracts.items():
                if key in current.contracts:
                    require(contract.label == current.contracts[key].label, "policy")
            db.execute("UPDATE meta SET revision=?, fingerprint=?, mapping=? WHERE singleton=1",
                       (current.revision,current.fingerprint,canonical(dict(current.audiences))))

    def quarantines(self):
        """Open incidents as (tenant, recipient, operation, reason) tuples. No values."""
        with self._transaction(write=False) as db:
            self._meta(db)
            return tuple((r["tenant"],r["recipient"],r["operation"],r["reason"]) for r in
                         db.execute("SELECT * FROM quarantine ORDER BY opened"))

    def acknowledge(self, tenant, recipient, operation, note):
        """Trusted, audited incident closure. History and charges are preserved.

        The disabled delivery stays counted against every audience. Only the
        quarantine on new operations is lifted. ``note`` is a short reference to the
        host's incident record, not free text about the subject.
        """
        require(type(note) is str and _NOTE.fullmatch(note), "invalid_request")
        with self._transaction() as db:
            self._meta(db)
            row = db.execute("SELECT * FROM quarantine WHERE tenant=? AND recipient=? AND operation=?",
                             (tenant,recipient,operation)).fetchone()
            require(row is not None, "invalid_request")
            db.execute("INSERT INTO incident VALUES (?,?,?,?,?,?,?)",
                       (tenant,recipient,operation,row["reason"],row["opened"],time.time(),note))
            db.execute("DELETE FROM quarantine WHERE tenant=? AND recipient=? AND operation=?",
                       (tenant,recipient,operation))

    def incidents(self):
        with self._transaction(write=False) as db:
            self._meta(db)
            return tuple((r["tenant"],r["recipient"],r["operation"],r["reason"],r["note"]) for r in
                         db.execute("SELECT * FROM incident ORDER BY acknowledged"))

    def pending_operations(self):
        """Every reserved or uncertain operation, for a reconcile scheduler."""
        with self._transaction(write=False) as db:
            self._meta(db)
            return tuple((r["tenant"],r["operation"],r["state"]) for r in
                         db.execute("SELECT tenant,operation,state FROM delivery "
                                    "WHERE state IN ('reserved','uncertain') ORDER BY lease"))

    # Accounting ----------------------------------------------------------------------

    def _admit(self, db, policy, intent, grant, label):
        self._meta(db,policy)
        prior = db.execute("SELECT * FROM delivery WHERE tenant=? AND operation=?",
                           (intent.tenant,intent.operation)).fetchone()
        generation = 1
        if prior is not None:
            require(prior["state"]=="unsent" and prior["ticket"]==grant.ticket and
                    prior["subject"]==intent.subject and prior["recipient"]==intent.recipient
                    and prior["label"]==label, "pending")
            generation = prior["generation"]+1
        clash = db.execute("SELECT 1 FROM delivery WHERE ticket=? AND NOT (tenant=? AND operation=?)",
                           (grant.ticket,intent.tenant,intent.operation)).fetchone()
        require(clash is None, "ticket_reused")
        viewers = policy.audiences.get(intent.recipient)
        require(viewers, "policy")
        # An open incident blocks every recipient that shares an observer with it.
        for q in db.execute("SELECT DISTINCT recipient FROM quarantine WHERE tenant=?", (intent.tenant,)):
            audience = policy.audiences.get(q["recipient"])
            require(audience is not None and not (set(audience) & set(viewers)), "quarantined")
        # A mapping can grow. Re-project past destinations into today's known pools.
        costs = {observer:[1, {label}] for observer in viewers}
        query = """SELECT recipient,label,COUNT(*) AS n FROM delivery
                   WHERE tenant=? AND subject=? AND state!='unsent' GROUP BY recipient,label"""
        for prior in db.execute(query,(intent.tenant,intent.subject)):
            audience = policy.audiences.get(prior["recipient"])
            require(audience, "policy")
            for observer in costs.keys() & set(audience):
                costs[observer][0] += prior["n"]
                costs[observer][1].add(prior["label"])
        for count,labels in costs.values():
            require(count <= policy.max_calls and len(labels) <= policy.max_labels, "budget")
            require(not any(banned <= labels for banned in policy.deny_together), "budget")
        return generation

    def preview(self, policy, intent, grant, label):
        with self._transaction(write=False) as db:
            if intent.recipient is None:
                self._meta(db,policy)
                return 0
            return self._admit(db,policy,intent,grant,label)

    def reserve(self, policy, intent, grant, reservation, live, owner="", lease=0.0):
        """Atomically budget and charge BEFORE handing control to a sink."""
        require(type(reservation) is Reservation and type(owner) is str and type(lease) in (int, float),
                "invalid_request")
        sealed = self.seal(reservation)
        with self._transaction() as db:
            n = self._admit(db,policy,intent,grant,reservation.label)
            require(n == reservation.generation, "stale_plan")
            if n > 1:
                cols = ",".join(_DELIVERY)
                db.execute(f"INSERT INTO attempt ({cols},replaced) SELECT {cols},? FROM delivery "
                           "WHERE tenant=? AND operation=? AND state='unsent'",
                           (time.time(),intent.tenant,intent.operation))
                db.execute("DELETE FROM delivery WHERE tenant=? AND operation=? AND state='unsent'",
                           (intent.tenant,intent.operation))
            db.execute(f"INSERT INTO delivery ({','.join(_DELIVERY)}) VALUES (?,?,?,?,?,?,?,?,?,?,'reserved',?,?)",
                       tuple(getattr(sealed,f.name) for f in fields(Reservation)) + (owner, float(lease)))
            live()

    def attempts(self, tenant, operation):
        """Number of earlier, certainly unsent attempts preserved for audit."""
        with self._transaction(write=False) as db:
            self._meta(db)
            return db.execute("SELECT COUNT(*) FROM attempt WHERE tenant=? AND operation=?",
                              (tenant,operation)).fetchone()[0]

    def _row(self, db, tenant, operation):
        row = db.execute("SELECT * FROM delivery WHERE tenant=? AND operation=?",(tenant,operation)).fetchone()
        require(row is not None, "invalid_request")
        return row

    def status(self, tenant, operation):
        with self._transaction(write=False) as db:
            self._meta(db)
            return self._row(db,tenant,operation)["state"]

    def pending(self, tenant, operation):
        with self._transaction(write=False) as db:
            self._meta(db)
            row = self._row(db,tenant,operation)
            require(row["state"] in ("reserved","uncertain"), "pending")
            return SealedReservation(**{f.name:row[f.name] for f in fields(Reservation)})

    def lease(self, tenant, operation):
        with self._transaction(write=False) as db:
            self._meta(db)
            row = self._row(db,tenant,operation)
            return Lease(row["state"], row["owner"], row["lease"])

    def transition(self, reservation, state, *, reconciliation=False, owner=None, reason="state_disagreement"):
        require(state in ("settled","unsent","disabled","uncertain"), "invalid_request")
        require(not reconciliation or state in ("settled","disabled","uncertain"), "invalid_request")
        sealed = self.seal(reservation)
        with self._transaction() as db:
            self._meta(db)
            row = self._row(db,sealed.tenant,sealed.operation)
            require(all(row[f.name]==getattr(sealed,f.name) for f in fields(Reservation)), "state_disagreement")
            if reconciliation:
                require(row["state"] in ("reserved","uncertain"), "pending")
                require(state != "uncertain" or row["state"] == "reserved", "pending")
            else:
                require(row["state"]=="reserved", "pending")
                require(owner is None or row["owner"]==owner, "in_flight")
            if state == "disabled":
                db.execute("INSERT OR IGNORE INTO quarantine VALUES (?,?,?,?,?)",
                           (sealed.tenant,sealed.recipient,sealed.operation,reason,time.time()))
            db.execute("UPDATE delivery SET state=? WHERE tenant=? AND operation=?",
                       (state,sealed.tenant,sealed.operation))
