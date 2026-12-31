"""Single-process reference authority. Only a trusted host may provision records or grants."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import re
from threading import RLock
import time

from .evidence import Binding, EvidenceError, Field, Register, identifier, resolve_field, resolve_note
from ..types import name
from .contracts import Hold, require, version


@dataclass(frozen=True, slots=True, repr=False)
class Intent:
    tenant: str
    subject: str
    order: str
    principal: str
    purpose: str
    contract: str
    recipient: str | None
    operation: str

    def validate(self):
        require(all(identifier(k) for k in (self.tenant,self.subject,self.order,self.operation)),
                "invalid_request")
        require(all(name(k) for k in (self.principal,self.purpose,self.contract)), "invalid_request")
        require(self.recipient is None or name(self.recipient), "invalid_request")


@dataclass(frozen=True, slots=True, repr=False)
class Grant:
    intent: Intent
    revision: int
    policy_revision: int
    valid_from: int
    expires: int
    sources: tuple[Binding, ...]
    ticket: str | None = None

    def validate(self):
        require(type(self.intent) is Intent, "invalid_request")
        self.intent.validate()
        require(version(self.revision) and version(self.policy_revision), "invalid_request")
        require(type(self.valid_from) is int and type(self.expires) is int
                and 0 <= self.valid_from < self.expires < 2**53, "invalid_request")
        if self.intent.recipient is None:
            require(self.ticket is None, "invalid_request")
        else:
            require(type(self.ticket) is str and re.fullmatch(r"[a-f0-9]{32}",self.ticket), "invalid_request")
        require(type(self.sources) is tuple and 1 <= len(self.sources) <= 3, "invalid_request")
        for b in self.sources:
            require(type(b) is Binding, "invalid_request")
            try:
                b.validate()
            except EvidenceError:
                raise Hold("Disclosure withheld", "invalid_request") from None
            require((b.tenant,b.subject,b.order)==(self.intent.tenant,self.intent.subject,self.intent.order),
                    "invalid_request")


def _key(binding):
    return (binding.tenant,binding.subject,binding.order,binding.issuer,binding.record,binding.role)


class Authority:
    """In-memory source of current host assertions. Not an authentication service.

    All updates and actual final uses must share this instance and its critical section.
    The host must authenticate identities, scopes, records, time and revocations. See
    :mod:`privacy_engine.host` for a reference persistent, authenticated grant store.

    Plans depend only on the versions of their own grant and source records, so an
    unrelated update no longer invalidates every outstanding plan. The supplied clock
    is treated as a high-water mark: a clock that steps backwards cannot revalidate
    an expired grant.
    """
    def __init__(self, *, clock=time.time):
        self._clock = clock
        self._lock = RLock()
        self._grants = {}
        self._records = {}
        self._revoked = set()
        self._versions = {}
        self._high = None

    @contextmanager
    def locked(self):
        with self._lock:
            yield

    def _bump(self, key):
        self._versions[key] = self._versions.get(key, 0) + 1

    def _now(self):
        now = self._clock()
        require(type(now) in (int, float) and now == now, "authority")
        with self._lock:
            if self._high is None or now > self._high:
                self._high = now
            return self._high

    def register(self, record: Field | Register, raw: bytes):
        require(type(record) in (Field,Register) and type(record.binding) is Binding, "invalid_request")
        require(type(raw) is bytes and 0 < len(raw) <= 65536, "invalid_request")
        try:
            record.binding.validate()
        except EvidenceError:
            raise Hold("Disclosure withheld", "invalid_request") from None
        key = _key(record.binding)
        with self._lock:
            old = self._records.get(key)
            require(old is None or old[0].binding.revision < record.binding.revision, "stale_plan")
            self._records[key] = (record,raw)
            self._bump(("record",) + key)

    def grant(self, grant: Grant):
        require(type(grant) is Grant, "invalid_request")
        grant.validate()
        key = grant.intent.tenant,grant.intent.operation
        with self._lock:
            old = self._grants.get(key)
            require(old is None or old.revision < grant.revision, "authority")
            self._grants[key] = grant
            self._revoked.discard(key)
            self._bump(("grant",) + key)

    def revoke(self, tenant: str, operation: str):
        with self._lock:
            key = tenant,operation
            require(key in self._grants, "authority")
            self._revoked.add(key)
            self._bump(("grant",) + key)

    def _current(self, intent, policy):
        key = intent.tenant,intent.operation
        grant = self._grants.get(key)
        require(grant is not None and key not in self._revoked and grant.intent == intent, "authority")
        require(grant.policy_revision == policy.revision, "authority")
        require(grant.valid_from <= self._now() < grant.expires, "authority")
        contract = policy.contracts.get(intent.contract)
        require(contract is not None and (intent.principal,intent.purpose)==(contract.principal,contract.purpose),
                "policy")
        if contract.output == "local":
            require(intent.recipient is None, "policy")
        else:
            require(intent.recipient in contract.recipients and policy.visibility=="calls", "policy")
        return grant,contract

    def _snapshot(self, grant):
        key = grant.intent.tenant, grant.intent.operation
        keys = [("grant",) + key] + [("record",) + _key(b) for b in grant.sources]
        return tuple((k, self._versions.get(k, 0)) for k in keys)

    def resolve(self, intent, policy):
        """Resolve every declared operand each time. Call under locked()."""
        grant,contract = self._current(intent,policy)
        require(len(grant.sources)==len(contract.slots), "policy")
        facts = []
        for b,slot in zip(grant.sources,contract.slots,strict=True):
            require((b.role,b.issuer)==(slot.role,slot.issuer), "policy")
            value = self._records.get(_key(b))
            require(value is not None, "evidence")
            record, raw = value
            try:
                if slot.path is None:
                    fact = resolve_note(raw,b,record)
                else:
                    require(type(record) is Field and slot.path==record.path, "evidence")
                    fact = resolve_field(raw,b,record)
            except EvidenceError:
                raise Hold("Disclosure withheld", "evidence") from None
            require(fact.kind==slot.kind, "evidence")
            facts.append(fact)
        return self._snapshot(grant),grant,contract,tuple(facts)

    def confirm(self, intent, policy, revision):
        grant, _ = self._current(intent, policy)
        require(self._snapshot(grant)==revision, "stale_plan")
