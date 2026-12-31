"""Exact, versioned local facts. The host authenticates registries, not the reader."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
import re
import unicodedata

from ..types import ProtectionError, name


class EvidenceError(ProtectionError):
    """Insufficient binding for a local operand."""


def _need(ok):
    if not ok:
        raise EvidenceError("Unverified local evidence")


def identifier(s):
    return type(s) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", s) is not None


@dataclass(frozen=True, slots=True, repr=False)
class Binding:
    tenant: str
    subject: str
    issuer: str
    order: str
    record: str
    revision: int
    role: str

    def validate(self):
        _need(all(identifier(s) for s in (self.tenant, self.subject, self.issuer, self.order, self.record)))
        _need(name(self.role) and type(self.revision) is int and 1 <= self.revision < 2**53)


@dataclass(frozen=True, slots=True, repr=False)
class Event:
    reference: str
    kind: str
    replaces: str | None
    cents: int


@dataclass(frozen=True, slots=True, repr=False)
class Register:
    """Trusted upstream edition and complete per-order event history. No offsets."""
    binding: Binding
    digest: str
    events: tuple[Event, ...]
    currency: str = "SGD"
    active: bool = True


@dataclass(frozen=True, slots=True, repr=False)
class Field:
    """One separately authorised scalar, indexed by an immutable record and field path."""
    binding: Binding
    digest: str
    path: tuple[str, ...]
    kind: str
    active: bool = True


@dataclass(frozen=True, slots=True, repr=False)
class Fact:
    """Local verification output. No capability to use or release it."""
    binding: Binding
    digest: str
    kind: str
    value: str | int
    start: int
    end: int
    path: tuple[str, ...]
    chain: tuple[str, ...] = ()

    def __reduce_ex__(self, protocol):
        raise TypeError("Local evidence cannot be serialized")


def _authenticate(raw, expected, record):
    _need(type(raw) is bytes and 0 < len(raw) <= 65536)
    _need(type(expected) is Binding and type(record.binding) is Binding)
    expected.validate()
    record.binding.validate()
    _need(record.active is True and expected == record.binding)
    _need(type(record.digest) is str and sha256(raw).hexdigest() == record.digest)
    try:
        data = raw.decode("utf-8", "strict")
    except UnicodeError:
        raise EvidenceError("Invalid encoding") from None
    _need(all(c == "\n" or not unicodedata.category(c).startswith("C") for c in data))
    _need(not any(c in "\u2028\u2029" for c in data))
    return data


def _scalar(text, kind):
    # The complete canonical field is committed by a trusted ledger. No float conversion.
    if kind in ("integer", "minor"):
        _need(re.fullmatch(r"0|[1-9][0-9]{0,11}", text))
        return int(text)
    if kind == "date":
        _need(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text))
        try:
            _need(date.fromisoformat(text).isoformat() == text)
        except ValueError:
            raise EvidenceError("Invalid date") from None
        return text
    if kind == "time":
        _need(re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]", text))
        return text
    if kind == "code":
        _need(identifier(text))
        return text
    raise EvidenceError("Unsupported field type")


def resolve_field(raw: bytes, expected: Binding, field: Field) -> Fact:
    """One complete ledger field. The host verifies the path and register outside this call."""
    _need(type(field) is Field)
    data = _authenticate(raw, expected, field)
    _need(type(field.path) is tuple and 1 <= len(field.path) <= 12 and all(map(name, field.path)))
    _need(type(field.kind) is str)
    if field.kind.startswith("money_"):
        _need(re.fullmatch(r"money_[A-Z]{3}", field.kind))
        value = _scalar(data, "minor")
    else:
        _need(field.kind in ("integer", "date", "time", "code"))
        value = _scalar(data, field.kind)
    return Fact(expected, field.digest, field.kind, value, 0, len(raw), field.path)


_REFERENCE = re.compile(r"(?<!\w)[A-Z]{2}[0-9]{2}(?!\w)")
_MONEY = re.compile(r"(?<!\w)([A-Z]{3}) ((?:0|[1-9][0-9]{0,8})\.[0-9]{2})(?!\w|[.,][0-9])")


def _history(events):
    _need(type(events) is tuple and 1 <= len(events) <= 128)
    by_key, successor = {}, {}
    for event in events:
        _need(type(event) is Event and type(event.reference) is str)
        _need(_REFERENCE.fullmatch(event.reference) and event.reference not in by_key)
        _need(type(event.cents) is int and 0 <= event.cents <= 99_999_999_999)
        _need(type(event.kind) is str and event.kind in ("bill", "quote", "paid", "void"))
        _need(event.replaces is None or type(event.replaces) is str)
        _need(event.kind in ("bill", "void") or event.replaces is None)
        if event.kind in ("bill", "void"):
            _need(event.replaces not in successor)
            successor[event.replaces] = event.reference
        by_key[event.reference] = event
    chain = []
    current = None
    while current in successor:
        current = successor[current]
        _need(current not in chain and by_key[current].kind == "bill")
        chain.append(current)
    _need(0 < len(chain) == len(successor))
    return by_key, tuple(chain)


def resolve_note(raw: bytes, expected: Binding, register: Register,
                 proposals: tuple[tuple[int, int], ...] | None = None) -> Fact:
    """Check an issuer's line convention against its register. No semantic inference here.

    Locations are half-open original UTF-8 byte ranges. If proposals are supplied they
    may only narrow the independently derived result. None means use full resolution.
    """
    _need(type(register) is Register and type(expected) is Binding)
    _need(expected.role == "invoice_amount" and type(register.currency) is str)
    _need(re.fullmatch(r"[A-Z]{3}", register.currency))
    body = _authenticate(raw, expected, register)
    entries, chain = _history(register.events)
    seen = set()
    found = None
    offset = 0
    lines = body.split("\n")
    _need(len(lines) == len(entries))
    for n, line in enumerate(lines, 1):
        refs = _REFERENCE.findall(line)
        amounts = list(_MONEY.finditer(line))
        _need(len(refs) == len(amounts) == 1)
        ref, amount = refs[0], amounts[0]
        _need(ref in entries and ref not in seen)
        seen.add(ref)
        _need(amount[1] == register.currency)
        cents = int(amount[2].replace(".", ""))
        _need(cents == entries[ref].cents)
        if ref == chain[-1]:
            i = offset + len(line[:amount.start()].encode())
            j = i + len(amount[0].encode())
            _need(raw[i:j] == amount[0].encode())
            found = Fact(expected, register.digest, "money_" + register.currency, cents, i, j,
                         ("line", str(n), ref), chain)
        offset += 1 + len(line.encode())
    _need(seen == entries.keys() and found is not None)
    if proposals is not None:
        _need(type(proposals) is tuple and 1 <= len(proposals) <= 128)
        for pair in proposals:
            _need(type(pair) is tuple and len(pair) == 2 and all(type(v) is int for v in pair))
            _need(0 <= pair[0] < pair[1] <= len(raw))
        _need((found.start, found.end) in proposals)
    return found


class StructuredNoteResolver:
    """Optional issuer-registered note convention resolver (line IDs + ISO money)."""

    def resolve(
        self,
        raw: bytes,
        expected: Binding,
        register: Register,
        proposals: tuple[tuple[int, int], ...] | None = None,
    ) -> Fact:
        return resolve_note(raw, expected, register, proposals=proposals)
