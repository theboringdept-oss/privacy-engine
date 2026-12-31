"""Developer-owned disclosure policy. No executable policy expressions."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

from ..policy import _read
from ..types import InvalidPolicy, ProtectionError, name


#: Fixed, value-free reason codes. They are diagnostics for the trusted host's own
#: logs and runbooks. Never forward them to a recipient or an untrusted caller,
#: because some (for example ``budget``) describe disclosure history.
REASONS = frozenset((
    "withheld",            # unspecified refusal (legacy default)
    "invalid_request",     # malformed intent, handle or argument
    "authority",           # grant missing, revoked, expired, mismatched or clock regression
    "policy",              # contract, principal, purpose or recipient not permitted
    "evidence",            # authoritative source missing, stale or unresolvable
    "detector",            # local detector or projection vetoed the output
    "veto",                # host veto callback refused
    "budget",              # audience call, label or combination limit reached
    "quarantined",         # this tenant and recipient have an unacknowledged incident
    "journal_unavailable", # history store missing, locked or unreadable
    "journal_identity",    # wrong journal, version or rolled back copy
    "journal_policy",      # journal is bound to a different policy revision
    "pending",             # the operation already has history that blocks reuse
    "ticket_reused",       # a ticket belongs to another operation
    "invalid_handle",      # unknown, reused or foreign handle
    "expired_plan",        # plan deadline passed
    "stale_plan",          # authority, evidence or policy changed since prepare
    "recipient",           # no matching sink, or the sink identity changed
    "in_flight",           # another worker holds a live lease on this operation
    "receipt_disagreement",
    "state_disagreement",
    "capacity",            # too many outstanding plans
    "internal",            # unexpected exception, including host sink defects
))


class Hold(ProtectionError):
    """Do not use a candidate when planning, proof, accounting or readback fails.

    ``reason`` is one of :data:`REASONS`. The message never contains values.
    """

    def __init__(self, message="Disclosure withheld", reason="withheld"):
        super().__init__(message)
        self.reason = reason if reason in REASONS else "withheld"


def require(test, reason="withheld"):
    if not test:
        raise Hold("Disclosure withheld", reason)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def version(n):
    return type(n) is int and 0 < n < 2**53


def _check(ok):
    if not ok:
        raise InvalidPolicy("Invalid disclosure policy")


def _names(seq, *, minimum=1):
    _check(type(seq) is list and minimum <= len(seq) <= 64 and all(map(name,seq)))
    _check(len(set(seq)) == len(seq))
    return tuple(sorted(seq))


@dataclass(frozen=True, slots=True)
class Slot:
    role: str
    issuer: str
    kind: str
    path: tuple[str, ...] | None

    @classmethod
    def parse(cls, raw):
        _check(type(raw) is dict and set(raw)=={"role","issuer","kind","path"})
        role, issuer, kind, path = (raw[k] for k in ("role","issuer","kind","path"))
        _check(name(role) and name(issuer) and type(kind) is str)
        _check(kind in ("date","time","integer","code") or re.fullmatch("money_[A-Z]{3}",kind))
        if path is None:
            _check(role=="invoice_amount" and kind.startswith("money_"))
        else:
            _check(type(path) is list and 1 <= len(path) <= 12 and all(map(name,path)))
        return cls(role,issuer,kind,tuple(path) if path is not None else None)


@dataclass(frozen=True, slots=True)
class Contract:
    principal: str
    purpose: str
    recipients: tuple[str, ...]
    output: str
    recipe: str
    label: str
    slots: tuple[Slot, ...]

    @classmethod
    def parse(cls, raw):
        required = {"principal","purpose","recipients","output","recipe","label","slots"}
        _check(type(raw) is dict and set(raw)==required)
        _check(all(name(raw[k]) for k in ("principal","purpose","label","recipe","output")))
        output, recipe = raw["output"], raw["recipe"]
        _check(output in ("local","decision","exact"))
        recipients = _names(raw["recipients"], minimum=0)
        _check(bool(recipients) == (output!="local"))
        _check(type(raw["slots"]) is list and 1 <= len(raw["slots"]) <= 3)
        slots = tuple(Slot.parse(s) for s in raw["slots"])
        _check(len({slot.kind for slot in slots}) == 1)
        _check(len({(s.role,s.issuer,s.path) for s in slots}) == len(slots))
        kind = slots[0].kind
        if output == "exact":
            _check(recipe=="project" and len(slots)==1)
            roles = ({"invoice_amount","money"} if kind.startswith("money_") else
                     {"date","transaction_date","document_date"} if kind=="date" else
                     {"time","attendance_time"} if kind=="time" else set())
            _check(slots[0].role in roles)
        else:
            _check(recipe in ("equal","within") and len(slots)==(2 if recipe=="equal" else 3))
            _check(recipe != "within" or kind != "code")
        return cls(raw["principal"],raw["purpose"],recipients,output,recipe,raw["label"],slots)


class DisclosurePolicy:
    """Construct only from validated data. Stored policy bytes bind the journal revision."""
    __slots__ = ("revision","max_calls","max_labels","visibility","audiences","deny_together",
                 "contracts","fingerprint")

    def __init__(self, source):
        if isinstance(source,(Path,str)):
            source = _read(source)
        keys = {"revision","max_calls","max_labels","visibility","audiences","deny_together","contracts"}
        _check(type(source) is dict and set(source)==keys)
        for k in ("revision","max_calls","max_labels"):
            _check(version(source[k]))
            object.__setattr__(self, k,source[k])
        _check(self.max_calls <= 1024 and self.max_labels <= 64)
        _check(source["visibility"] in ("calls","scheduled"))
        object.__setattr__(self, "visibility",source["visibility"])
        a = source["audiences"]
        _check(type(a) is dict and len(a)<=128 and all(map(name,a)))
        object.__setattr__(self, "audiences", MappingProxyType({k:_names(v) for k,v in a.items()}))
        d = source["deny_together"]
        _check(type(d) is list and len(d)<=128)
        object.__setattr__(self, "deny_together",tuple(frozenset(_names(g)) for g in d))
        c = source["contracts"]
        _check(type(c) is dict and 1 <= len(c) <= 128 and all(map(name,c)))
        contracts = {k:Contract.parse(v) for k,v in c.items()}
        _check(all(set(v.recipients) <= set(a) for v in contracts.values()))
        object.__setattr__(self,"contracts",MappingProxyType(contracts))
        object.__setattr__(self,"fingerprint",sha256(canonical(source)).hexdigest())

    def __setattr__(self, name_, value):
        raise AttributeError("Immutable policy")


class ActionBudgetPolicy:
    """Lightweight cumulative-exposure policy for arbitrary agent tool calls or APIs.

    Unlike :class:`DisclosurePolicy`, this policy requires no rigid 3-slot ``Contract``
    definitions: specify ``audiences``, ``max_calls``, ``max_labels``, ``visibility``,
    and ``deny_together`` directly.
    """

    __slots__ = (
        "revision",
        "max_calls",
        "max_labels",
        "visibility",
        "audiences",
        "deny_together",
        "contracts",
        "fingerprint",
    )

    def __init__(self, source):
        if isinstance(source, (Path, str)):
            source = _read(source)
        allowed_keys = {
            "revision",
            "max_calls",
            "max_labels",
            "visibility",
            "audiences",
            "deny_together",
            "contracts",
        }
        required_keys = {"revision", "max_calls", "max_labels", "audiences"}
        _check(
            type(source) is dict
            and required_keys <= set(source) <= allowed_keys
        )
        for k in ("revision", "max_calls", "max_labels"):
            _check(version(source[k]))
            object.__setattr__(self, k, source[k])
        _check(self.max_calls <= 1024 and self.max_labels <= 64)
        visibility = source.get("visibility", "calls")
        _check(visibility in ("calls", "scheduled"))
        object.__setattr__(self, "visibility", visibility)
        a = source["audiences"]
        _check(type(a) is dict and len(a) <= 128 and all(map(name, a)))
        object.__setattr__(self, "audiences", MappingProxyType({k: _names(v) for k, v in a.items()}))
        d = source.get("deny_together", [])
        _check(type(d) is list and len(d) <= 128)
        object.__setattr__(self, "deny_together", tuple(frozenset(_names(g)) for g in d))
        raw_contracts = source.get("contracts", {})
        _check(type(raw_contracts) is dict and len(raw_contracts) <= 128 and all(map(name, raw_contracts)))
        contracts = {k: Contract.parse(v) for k, v in raw_contracts.items()}
        _check(all(set(v.recipients) <= set(a) for v in contracts.values()))
        object.__setattr__(self, "contracts", MappingProxyType(contracts))
        norm = {
            "revision": self.revision,
            "max_calls": self.max_calls,
            "max_labels": self.max_labels,
            "visibility": self.visibility,
            "audiences": {k: list(v) for k, v in self.audiences.items()},
            "deny_together": [sorted(g) for g in self.deny_together],
            "contracts": raw_contracts,
        }
        object.__setattr__(self, "fingerprint", sha256(canonical(norm)).hexdigest())

    def __setattr__(self, name_, value):
        raise AttributeError("Immutable policy")
