"""Local references have no copy of the original text."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol, Iterable, Literal
import math
import re


class ProtectionError(Exception):
    """Generic refusal. Never forwards messages from extensions or parsers."""


class InvalidPolicy(ValueError):
    pass


class Refuse(Exception):
    pass


def name(x):
    return type(x) is str and bool(re.fullmatch(r"[a-z][a-z0-9_]{0,47}", x))


@dataclass(slots=True, frozen=True, repr=False)
class Source:
    """Caller-owned coordinates, in code points and optional page pixels."""

    path: tuple[str | int, ...] = ()
    page: int | None = None
    box: tuple[int, int, int, int] | None = None

    def __post_init__(self):
        if (
            type(self.path) is not tuple
            or len(self.path) > 16
            or any(not (name(v) or type(v) is int and 0 <= v < 1000000) for v in self.path)
        ):
            raise ProtectionError("Invalid source")
        if self.page is not None and (type(self.page) is not int or not 0 <= self.page < 100000):
            raise ProtectionError("Invalid page")
        if self.box is not None and not (
            type(self.box) is tuple
            and self.page is not None
            and len(self.box) == 4
            and all(type(v) is int and 0 <= v < 1000000 for v in self.box)
            and self.box[2] > self.box[0]
            and self.box[3] > self.box[1]
        ):
            raise ProtectionError("Invalid bounds")


@dataclass(frozen=True, slots=True)
class Finding:
    """Source intervals are half open. Scores are evidence, never permission."""

    start: int
    end: int
    category: str
    confidence: float
    origin: str = "extension"
    role: str = "other"
    sensitivity: float | None = None
    uncertainty: float | None = None
    related: tuple[int, int] | None = None
    source: Source = field(default_factory=Source, repr=False)

    def validate(self, size):
        def valid(a, b):
            return type(a) is int and type(b) is int and 0 <= a < b <= size

        if not valid(self.start, self.end) or not all(
            name(t) for t in (self.category, self.origin, self.role)
        ):
            raise Refuse("invalid_finding")
        for v in (self.confidence, self.sensitivity, self.uncertainty):
            if v is not None and (
                type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            ):
                raise Refuse("invalid_score")
        if self.confidence is None or self.category == "outside":
            raise Refuse("invalid_category")
        r = self.related
        if r is not None and not (type(r) is tuple and len(r) == 2 and valid(*r)):
            raise Refuse("invalid_relation")


class Recogniser(Protocol):
    def __call__(self, text: str) -> Iterable[Finding]: ...


@dataclass(frozen=True, slots=True)
class Entity:
    start: int
    end: int
    category: str
    evidence: tuple[Finding, ...]
    source: Source = field(repr=False)

    @property
    def confidence(self):
        return max((a.confidence for a in self.evidence if a.category == self.category), default=0.0)

    @property
    def alternatives(self):
        return tuple(sorted({f.category for f in self.evidence} - {self.category}))


@dataclass(frozen=True, slots=True)
class Action:
    entity: Entity
    action: Literal["remove", "pseudonymise", "generalise", "retain", "withhold"]


@dataclass(frozen=True, slots=True)
class Audit:
    allowed: bool
    reason: str
    counts: tuple[tuple[str, int], ...] = ()
    actions: tuple[Action, ...] = field(default=(), repr=False)


@dataclass(slots=True, frozen=True, repr=False)
class RestoreCheck:
    """Trusted authorizer receives scope only. No original values or text."""

    principal: str
    purpose: str
    categories: frozenset[str]
    uses: int


class Authorise(Protocol):
    def __call__(self, check: RestoreCheck) -> bool: ...


@dataclass(frozen=True, slots=True, repr=False)
class RetentionCheck:
    """Application-local request to keep a value. Never log, export or send this object."""

    principal: str
    source: Source
    category: str
    start: int
    end: int
    value: str


@dataclass(frozen=True, slots=True, repr=False)
class ReleaseCheck:
    """Local final review of one complete UTF-8 candidate. Never log or forward it."""

    principal: str
    kind: Literal["text", "json"]
    retained: tuple[RetentionCheck, ...]
    candidate: bytes

    def __reduce_ex__(self, protocol):
        raise TypeError("Local review cannot be serialized")
