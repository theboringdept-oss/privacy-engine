"""Local privacy engine: detection, redaction, pseudonymisation, and restoration.

No network transport. Only an authorised payload should leave the host.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from .detectors import ModelInfo, ModelUnavailable, Registration, load_native_detector
from .normalize import MAX_CHARS, normalized
from .policy import Policy
from .recognise import MARKER, Recognisers, _DATE, _TIME, _AMT
from .regional import get_packs
from .session import Protected, Receipt, Session, _Draft
from .taxonomy import role_of
from .types import (
    Entity,
    Finding,
    InvalidPolicy,
    ProtectionError,
    Refuse,
    ReleaseCheck,
    RestoreCheck,
    RetentionCheck,
    Source,
    name,
)

_TOKEN = re.compile(r"\[\[pe:(?:[a-f0-9]{32}|[bcdfghjkmnpqrstv]{32})\]\]")
_GENERIC = re.compile(r"(?i)\[+\s*p[\s._-]*e\s*[:#]")
_TRUST_SHAPES = {
    k: re.compile(p, re.I)
    for ks, p in (
        ("invoice_amount money", _AMT),
        ("date date_of_birth transaction_date document_date", _DATE),
        ("time attendance_time", _TIME),
        ("currency", r"[a-z]{3}|[a-z]{0,2}[$€£¥₹]"),
    )
    for k in ks.split()
}
_REASONS = frozenset(
    "policy unsupported_text controls unsupported_normalisation reserved_marker session "
    "session_limit mapping_limit too_many_findings schema approval egress source "
    "unsupported_media length invalid_span".split()
)


def _json_text(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _barrier(n: int) -> str:
    """Same-length delimiter barrier preventing Pass-2 cues from jumping masked gaps."""
    if n <= 0:
        return ""
    if n == 1:
        return ";"
    return ";" + " " * (n - 2) + ";"


def _coarse(k, s):
    if k in ("postal_code", "location", "address"):
        return "[geographic area]"
    if k in ("document_date", "transaction_date", "date", "date_of_birth"):
        v = re.findall(r"(?<!\d)(?:19|20)[0-9]{2}(?!\d)", s)
        return "[year " + v[0] + "]" if len(v) == 1 else "[date]"
    if k in ("money", "invoice_amount", "salary"):
        return "[monetary figure]"
    return "[category]"


def _word_boundary_pattern(literal: str) -> re.Pattern[str]:
    prefix = r"(?<!\w)" if literal[0].isalnum() else ""
    suffix = r"(?!\w)" if literal[-1].isalnum() else ""
    return re.compile(prefix + re.escape(literal) + suffix, re.I)


def _contains(text, values):
    base = normalized(text).casefold()
    compact = None
    for literal in set(values):
        v = normalized(literal).strip().casefold()
        if len(v) < 3 or not any(c.isalnum() for c in v):
            continue
        if _word_boundary_pattern(v).search(base):
            return True
        if len(v) >= 7 and re.fullmatch(r"[\da-z()+ .-]+", v) and sum(c.isdigit() for c in v) >= 7:
            if compact is None:
                compact = re.sub(r"[()+ .-]", "", base)
            if re.sub(r"[()+ .-]", "", v) in compact:
                return True
    return False


class PrivacyEngine:
    """A detector proposes findings. Policy and host authority control actions."""

    def __init__(
        self,
        policy=None,
        *,
        device="cpu",
        model="rules",
        registration=None,
        runtime=None,
        detectors=(),
        terms=None,
        regional=(),
        recognisers=(),
        authorise=None,
        approve_retain=None,
        check_release=None,
        markers="hex",
        threads=1,
    ):
        if device != "cpu":
            raise InvalidPolicy("Only local CPU inference is supported")
        if authorise is not None and not callable(authorise):
            raise InvalidPolicy("Invalid authoriser")
        self._policy = Policy.parse(policy)
        if (self._policy.require_approval or approve_retain is not None) and not callable(
            approve_retain
        ):
            raise InvalidPolicy("A local retention checker is required")
        if self._policy.require_release_check:
            if not callable(check_release):
                raise InvalidPolicy("A local release checker is required")
        elif check_release is not None:
            raise InvalidPolicy("Set require_release_check explicitly")
        self._check_release = check_release
        self._approve_retain = approve_retain
        if type(markers) is not str or markers not in ("letters", "hex"):
            raise InvalidPolicy("Unsupported marker style")
        self._markers = markers
        self._authorise = authorise
        self._owner = object()

        det_list = tuple(detectors)
        for d in det_list:
            if not callable(d):
                raise InvalidPolicy("Each detector must be callable")

        if type(model) is str and model == "rules":
            if registration is not None or runtime is not None:
                raise ModelUnavailable("Rules mode cannot take native model registration or runtime")
            self._model_info = ModelInfo("rules", None, None, None)
            reader = None
        else:
            reader = load_native_detector(
                model,
                registration=registration,
                runtime=runtime,
                threads=threads,
            )
            self._model_info = reader.info

        all_terms = dict(self._policy.protected_terms)
        if terms is not None:
            if type(terms) is not dict or not all(type(v) in (tuple, list) for v in terms.values()):
                raise InvalidPolicy("Invalid terms")
            for key, values in terms.items():
                all_terms[key] = (*all_terms.get(key, ()), *values)

        builtin = get_packs(self._policy.regions)
        self._detector = Recognisers(
            categories=self._policy.custom,
            terms=all_terms,
            regional=builtin + tuple(regional),
            extensions=recognisers,
            neural=reader,
            detectors=det_list,
        )

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    @property
    def policy(self) -> Policy:
        return self._policy

    def inspect(self, text, *, source=Source()):
        return self._detector.inspect(text, source, policy=self._policy)

    def decisions(self, text, *, source=Source()):
        return tuple(
            self._policy.decide(entity)
            for entity in self.inspect(text, source=source)
        )

    def gateway(self, *, policy, authority, journal, sink=None, **options):
        """Create a Layer 2 host disclosure boundary."""
        from .disclosure import Gateway

        return Gateway(self, policy, authority, journal, sink, **options)

    def session(self, *, principal="local", ttl=300, max_requests=16):
        return Session(self._owner, principal, ttl, max_requests)

    def protect(self, text, *, session=None, principal="local", source=Source()):
        """Protect a plain text string in a session."""

        def handle(draft):
            if self.policy.require_schema:
                raise Refuse("schema")
            return self._field(draft, text, source, None)

        return self._run("text", handle, session, principal)

    def protect_json(self, data, *, schema, session=None, principal="local"):
        """Protect decoded dict/list data under a strict, developer-owned schema."""

        def handle(draft):
            if type(data) not in (dict, list):
                raise Refuse("schema")
            return _json_text(self._walk(data, schema, draft, ()))

        return self._run("json", handle, session, principal)

    def protect_dict(self, data, *, session=None, principal="local", skip_keys=()):
        """Schema-optional recursive protection for dicts/lists (e.g. tool args, logs).

        Refuses policies that enable ``require_schema=True`` or ``retain`` actions.
        """
        skip = frozenset(skip_keys)

        def handle(draft):
            if self.policy.require_schema or "retain" in self.policy.rules.values():
                raise Refuse("schema")
            if type(data) not in (dict, list):
                raise Refuse("schema")
            return _json_text(self._walk_untyped(data, draft, (), skip))

        return self._run("json", handle, session, principal)

    def protect_prompt(self, template, fields, *, schema, session=None, principal="local"):
        """Render a developer-owned closed template treating inserted fields as untrusted."""

        def handle(draft):
            from string import Formatter

            if (
                not self.policy.require_schema
                or type(fields) is not dict
                or not fields
                or type(schema) is not dict
                or set(fields) != set(schema)
                or len(fields) > 64
                or type(template) is not str
                or len(template) > 8192
            ):
                raise Refuse("schema")
            seen = set()
            pieces = []
            for literal, k, format_spec, conversion in Formatter().parse(template):
                if literal:
                    if self._detector._inspect(literal, Source(), policy=self._policy):
                        raise Refuse("egress")
                    pieces.append(literal)
                    draft.kept.append((literal, literal, ()))
                if k is None:
                    continue
                if not name(k) or k in seen or k not in fields or format_spec or conversion:
                    raise Refuse("schema")
                if type(schema[k]) is not str or type(fields[k]) not in (str, int, float):
                    raise Refuse("schema")
                value = self._walk(fields[k], schema[k], draft, (k,))
                pieces.append(value if type(value) is str else _json_text(value))
                seen.add(k)
            if seen != set(fields):
                raise Refuse("schema")
            rendered = "".join(pieces)
            check = _TOKEN.sub(lambda m: _barrier(len(m.group())), rendered)
            if MARKER.search(normalized(check)):
                raise Refuse("egress")
            for q in self._detector._inspect(check, Source(), policy=self._policy):
                if q.category not in {
                    "money",
                    "currency",
                    "date",
                    "time",
                    "invoice_amount",
                    "transaction_date",
                    "document_date",
                    "attendance_time",
                } or not _TRUST_SHAPES[q.category].fullmatch(
                    normalized(check[q.start : q.end]).strip()
                ):
                    raise Refuse("egress")
            return rendered

        return self._run("text", handle, session, principal)

    def protect_table(self, rows, *, columns, session=None, principal="local"):
        if type(columns) is not dict or not columns or type(rows) is not list:
            return self.withhold_media()
        return self.protect_json(rows, schema=[columns], session=session, principal=principal)

    def withhold_media(self):
        from .types import Audit

        return Protected(None, None, None, Audit(False, "unsupported_media"))

    def _walk_untyped(self, obj, draft, path, skip):
        draft.units += 1
        if len(path) > 16 or draft.units > 1024:
            raise Refuse("schema")
        if type(obj) is dict:
            if len(obj) > 256:
                raise Refuse("schema")
            out = {}
            for k, v in obj.items():
                if type(k) is not str:
                    raise Refuse("schema")
                if k in skip:
                    out[k] = v
                else:
                    out[k] = self._walk_untyped(v, draft, path + (k,), skip)
            return out
        if type(obj) is list:
            if len(obj) > 512:
                raise Refuse("schema")
            return [self._walk_untyped(v, draft, path + (i,), skip) for i, v in enumerate(obj)]
        if obj is None or type(obj) is bool:
            return obj
        if type(obj) is int:
            if abs(obj) > 2**53 - 1:
                raise Refuse("schema")
            return obj
        if type(obj) is float:
            if not math.isfinite(obj):
                raise Refuse("schema")
            return obj
        if type(obj) is str:
            if not obj:
                return obj
            src_path = tuple(p if (type(p) is int or name(p)) else "field" for p in path[:16])
            return self._field(draft, obj, Source(path=src_path), None)
        raise Refuse("unsupported_text")

    def _walk(self, obj, schema, draft, path):
        draft.units += 1
        if len(path) > 12 or draft.units > 512:
            raise Refuse("schema")
        if type(obj) is dict:
            if (
                type(schema) is not dict
                or len(obj) > 128
                or set(obj) != set(schema)
                or not all(name(k) for k in obj)
            ):
                raise Refuse("schema")
            return {k: self._walk(v, schema[k], draft, path + (k,)) for k, v in obj.items()}
        if type(obj) is list:
            if type(schema) is not list or len(schema) != 1 or len(obj) > 512:
                raise Refuse("schema")
            return [self._walk(v, schema[0], draft, path + (i,)) for i, v in enumerate(obj)]
        if type(schema) is not str or (schema != "text" and schema not in self.policy.rules):
            raise Refuse("schema")
        if schema == "text" and self.policy.require_schema:
            raise Refuse("schema")
        if obj is None:
            raise Refuse("schema")
        if type(obj) not in (str, int, float, bool) or (type(obj) is float and not math.isfinite(obj)):
            raise Refuse("schema")
        if type(obj) is int and abs(obj) > 2**53 - 1:
            raise Refuse("schema")
        if self.policy.rules.get(schema) == "retain" and type(obj) not in (str, int):
            raise Refuse("schema")
        raw = obj if type(obj) is str else _json_text(obj)
        if schema != "text" and not raw.strip():
            raise Refuse("schema")
        hint = None if schema == "text" else schema
        if hint is None and type(obj) is not str:
            raise Refuse("schema")
        after = self._field(draft, raw, Source(path=path), hint)
        return obj if raw == after else after

    def _field(self, draft, text, source, hint):
        if type(text) is not str:
            raise Refuse("unsupported_text")
        draft.size += len(text)
        if draft.size > MAX_CHARS:
            raise Refuse("length")
        findings = self._detector._inspect(
            text,
            source,
            hint,
            (*draft.session._reverse.values(), *draft.reverse.values()),
            policy=self._policy,
        )
        if findings:
            occupied = [(e.start, e.end) for e in findings]
            prop_terms: dict[str, str] = {}
            for entity in findings:
                mv = self.policy.decide(entity)
                if mv.action in ("remove", "pseudonymise", "generalise"):
                    raw_val = text[entity.start : entity.end].strip()
                    if len(raw_val) >= 3 and any(c.isalnum() for c in raw_val):
                        prop_terms.setdefault(raw_val.casefold(), (entity.category, raw_val))
            extras = []
            for cat, raw_val in prop_terms.values():
                for m in _word_boundary_pattern(raw_val).finditer(text):
                    ma, mb = m.span()
                    if any(not (mb <= oa or ma >= ob) for oa, ob in occupied):
                        continue
                    occupied.append((ma, mb))
                    extras.append(
                        Entity(
                            ma,
                            mb,
                            cat,
                            (Finding(ma, mb, cat, 1.0, "remembered", role_of(cat), source=source),),
                            source,
                        )
                    )
            if extras:
                findings = tuple(sorted((*findings, *extras), key=lambda e: e.start))
        out = []
        probe = []
        last = 0
        permits = []
        for entity in findings:
            move = self.policy.decide(entity)
            draft.actions.append(move)
            if move.action == "withhold":
                raise Refuse("policy")
            i, j = entity.start, entity.end
            raw = text[i:j]
            k = entity.category
            before = text[last:i]
            out.append(before)
            probe.append(before)
            if move.action == "retain":
                if (
                    hint != k
                    or k not in _TRUST_SHAPES
                    or (i, j) != (0, len(text))
                    or self._check_release is None
                    or self._approve_retain is None
                ):
                    raise Refuse("schema")
                if k in _TRUST_SHAPES and not _TRUST_SHAPES[k].fullmatch(normalized(raw).strip()):
                    raise Refuse("policy")
                if self._approve_retain is not None:
                    check = RetentionCheck(draft.session._principal, source, k, i, j, raw)
                    if self._approve_retain(check) is not True:
                        raise Refuse("approval")
                    if self._check_release is not None:
                        draft.approvals.append(check)
                repl = raw
                permits.append((i, j, k))
                probe.append(raw)
            else:
                draft.blocked.append(raw)
                if move.action == "remove":
                    repl = "[removed]"
                elif move.action == "generalise":
                    repl = _coarse(k, raw)
                elif move.action == "pseudonymise":
                    repl = draft.alias(k, raw)
                else:
                    raise Refuse("policy")
                # Delimiter barrier keeps exact code-point offsets while preventing
                # cue regexes from jumping across a masked value on Pass 2.
                probe.append(_barrier(j - i))
            out.append(repl)
            last = j
        out.append(text[last:])
        probe.append(text[last:])
        result = "".join(out)
        visible = "".join(probe)
        if findings:
            for item in self._detector._inspect(
                visible, source, None, policy=self._policy, include_neural=False
            ):
                if not any(
                    x <= item.start < item.end <= y
                    and (
                        item.category == cat
                        or any(
                            e.start == x and e.end == y and item.category in e.alternatives
                            for e in findings
                        )
                    )
                    for x, y, cat in permits
                ):
                    raise Refuse("egress")
        if _GENERIC.search(_TOKEN.sub("", result)):
            raise Refuse("egress")
        draft.kept.append((visible, _TOKEN.sub(" ", result), permits))
        return result

    def _run(self, kind, handle, session, principal):
        fresh = session is None
        if fresh:
            session = self.session(principal=principal)
        if type(session) is not Session:
            raise ProtectionError("Invalid local session")
        with session._lock:
            draft = _Draft(session, self.policy.restore, self._markers)
            reason = "refused"
            try:
                session._check(self._owner, principal)
                payload = handle(draft)
                if len(payload) > 4 * MAX_CHARS:
                    raise Refuse("length")
                if tuple(m.group() for m in _TOKEN.finditer(payload)) != tuple(draft.order):
                    raise Refuse("egress")
                if draft.blocked:
                    if self.policy.allow_equal_context:
                        content = "\n".join(raw for raw, _, _ in draft.kept)
                        parts = list(content)
                        offset = 0
                        for raw, _, allowed in draft.kept:
                            for i, j, _ in allowed:
                                parts[offset + i : offset + j] = " " * (j - i)
                            offset += len(raw) + 1
                        content = "".join(parts)
                    else:
                        content = "\n".join(after for _, after, _ in draft.kept)
                    if _contains(content, draft.blocked):
                        raise Refuse("egress")
                earlier = [v for _, v in session._reverse.values() if v is not None]
                if earlier and _contains("\n".join(t for _, t, _ in draft.kept), earlier):
                    raise Refuse("egress")
                session._check(self._owner, principal)
                if self._check_release is not None:
                    if session._uses >= session._limit:
                        raise Refuse("session_limit")
                    review = ReleaseCheck(
                        principal, kind, tuple(draft.approvals), payload.encode("utf-8")
                    )
                    if self._check_release(review) is not True:
                        raise Refuse("approval")
                    session._check(self._owner, principal)
                token = draft.commit(
                    kind, hashlib.sha256(payload.encode()).digest() if kind == "json" else None
                )
                return Protected(payload, session, token, draft.audit(True, "checked"))
            except Refuse as e:
                if e.args and type(e.args[0]) is str and e.args[0] in _REASONS:
                    reason = e.args[0]
            except Exception:
                reason = "reader_failure"
            if fresh:
                session.close()
            return Protected(None, None, None, draft.audit(False, reason))

    def _mask_new_findings(self, response: str, spans: list[tuple[int, int]]) -> str:
        padded = _TOKEN.sub(lambda m: _barrier(len(m.group())), response)
        pieces = []
        last = 0
        for item in self._detector._inspect(padded, Source(), policy=self._policy):
            action = self.policy.decide(item).action
            if action == "retain":
                continue
            if item.category == "unknown_sensitive" and action == "withhold":
                raise Refuse()
            i, j = item.start, item.end
            if any(x < j and i < y and not (i <= x and y <= j) for x, y in spans):
                raise Refuse()
            pieces.append(response[last:i])
            pieces.append(
                _coarse(item.category, response[i:j]) if action == "generalise" else "[removed]"
            )
            last = j
        pieces.append(response[last:])
        return "".join(pieces)

    def restore(
        self,
        response,
        *,
        session,
        request,
        principal="local",
        purpose="display",
        references="ordered",
        on_new_findings="refuse",
        allow_unreferenced=False,
    ):
        """Restore session pseudonyms for authenticated local display.

        A failed attempt consumes the receipt to prevent probing.
        """
        if (
            type(session) is not Session
            or type(request) is not Receipt
            or type(response) is not str
            or self._authorise is None
            or not name(purpose)
            or type(on_new_findings) is not str
            or on_new_findings not in ("refuse", "mask")
            or type(references) is not str
            or references not in ("ordered", "any")
            or type(allow_unreferenced) is not bool
        ):
            raise ProtectionError("Response not authorised")
        with session._lock:
            try:
                session._check(self._owner, principal)
                kind, allowed, stamp = session._pending.pop(request)
                if not response or len(response) > 4 * MAX_CHARS:
                    raise Refuse()
                if kind == "json":
                    if hashlib.sha256(response.encode()).digest() != stamp:
                        raise Refuse()
                elif kind == "text":
                    if len(response) > MAX_CHARS:
                        raise Refuse()
                else:
                    raise Refuse()
                refs = tuple(m.group() for m in _TOKEN.finditer(response))
                if not refs and not (allow_unreferenced and kind == "text"):
                    raise Refuse()
                if refs:
                    if references == "any":
                        issued = frozenset(allowed)
                        if any(ref not in issued for ref in refs):
                            raise Refuse()
                    else:
                        it = iter(allowed)
                        if any(ref not in it for ref in refs):
                            raise Refuse()
                plain = _TOKEN.sub(lambda m: _barrier(len(m.group())), response)
                if _GENERIC.search(plain) or MARKER.search(normalized(plain)):
                    raise Refuse()
                if kind == "text" and on_new_findings == "mask":
                    spans = [m.span() for m in _TOKEN.finditer(response)]
                    response = self._mask_new_findings(response, spans)
                    refs = tuple(m.group() for m in _TOKEN.finditer(response))
                    if not refs and not allow_unreferenced:
                        raise Refuse()
                    plain = _TOKEN.sub(lambda m: _barrier(len(m.group())), response)
                elif kind == "text":
                    for item in self._detector._inspect(plain, Source(), policy=self._policy):
                        if self.policy.decide(item).action != "retain":
                            raise Refuse()
                rev = session._reverse
                if kind == "text" and _contains(plain, [v for _, v in rev.values() if v is not None]):
                    raise Refuse()
                categories = frozenset(rev[r][0] for r in refs)
                if not categories <= self.policy.restore or any(rev[r][1] is None for r in refs):
                    raise Refuse()
                scope = RestoreCheck(principal, purpose, categories, len(refs))
                if self._authorise(scope) is not True:
                    raise Refuse()
                session._check(self._owner, principal)

                def local(m):
                    raw = rev[m.group()][1]
                    return _json_text(raw)[1:-1] if kind == "json" else raw

                result = _TOKEN.sub(local, response)
                if kind == "json":
                    json.loads(result)
                return result
            except Exception:
                pass
        raise ProtectionError("Response not authorised")

    def protect_batch(
        self,
        texts,
        *,
        session=None,
        principal="local",
        max_workers: int = 1,
    ) -> list[Protected]:
        """Protect a sequence of strings with optional bounded thread parallelism."""
        items = list(texts)
        if not items:
            return []
        if type(max_workers) is not int or max_workers < 1:
            raise InvalidPolicy("max_workers must be >= 1")
        if max_workers == 1 or len(items) == 1:
            return [self.protect(t, session=session, principal=principal) for t in items]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
            return list(
                ex.map(lambda t: self.protect(t, session=session, principal=principal), items)
            )
