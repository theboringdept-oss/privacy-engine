"""Authorised computation, exact final-use checks and recovery. No automatic send from protect()."""
from __future__ import annotations

from dataclasses import dataclass
import os
import secrets
from threading import RLock
import time
from types import MappingProxyType
from weakref import WeakKeyDictionary

from ..types import name
from .authority import Authority, Intent
from .contracts import canonical, DisclosurePolicy, Hold, require
from .journal import Journal, Reservation
from .transport import NOT_SENT, Receipt, envelope, fingerprint


class Handle:
    """Single-use by identity within the originating gateway."""
    __slots__ = ("__weakref__",)

    def __reduce_ex__(self, protocol):
        raise TypeError("Local handle")


@dataclass(frozen=True, slots=True, repr=False)
class Outcome:
    status: str
    decision: bool | None = None

    @property
    def delivered(self):
        return self.status=="settled"


@dataclass(frozen=True, slots=True, repr=False)
class _Plan:
    intent: Intent
    revision: tuple
    grant_revision: int
    policy: str
    generation: int
    digest: str


def _format(fact):
    if fact.kind.startswith("money_"):
        return f"{fact.kind[-3:]} {fact.value//100}.{fact.value%100:02d}"
    return fact.value


def _node():
    # os.uname avoids socket APIs, which the SDK never uses.
    try:
        return os.uname().nodename
    except AttributeError:
        return "unknown"


def _start_time(pid):
    """Process start time from /proc, to distinguish a reused PID. None if unknown."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            data = f.read()
        return data[data.rindex(b")") + 2:].split()[19].decode()
    except (OSError, ValueError, IndexError):
        return None


def _owner_alive(owner):
    """True unless a same-host owner process is certainly gone."""
    try:
        host, pid, started, _ = owner.split("|")
        pid = int(pid)
    except ValueError:
        return True
    if host != _node():
        return True  # cannot observe another machine; wait for the lease
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    current = _start_time(pid)
    return not (started != "?" and current is not None and current != started)


class Gateway:
    """One reference authority. Registry writes and final local effects share its lock.

    Assumes a trusted caller and sink, an integrity-protected journal and an accurate
    mapping from each destination to every observer. No generic text transport.

    Options
    -------
    veto
        Host callback ``veto(intent, label) -> False`` to permit. Anything else refuses.
    ttl
        Seconds a prepared plan stays valid (1-300).
    lease
        Seconds a reservation is protected from reconciliation by other workers. Set it
        above the sink's own delivery timeout (1-86400, default 300).
    readback_attempts, readback_delay
        Bounded readback retries after a positive receipt. A positive receipt that
        is still absent on readback becomes ``uncertain`` (charged, reconcilable),
        not a quarantine, so eventually consistent providers do not trip incidents.
    on_hold
        Optional host callback ``on_hold(reason, stage)`` receiving only fixed reason
        codes, for logs and metrics. Exceptions from it are ignored.
    debug
        Re-raise unexpected non-Hold exceptions (for example a TypeError in a host
        sink) instead of converting them to ``Hold(reason="internal")``. Development only.

    Lock order: gateway lock, then authority lock. The sink's ``receive`` runs under
    both so revocation is linearisable with delivery. ``readback`` runs outside them.
    A sink must therefore enforce its own timeout and must never call back into a
    gateway or authority.
    """
    def __init__(self, engine, policy, authority, journal, sink=None, *, veto=None, ttl=30, lease=300,
                 readback_attempts=1, readback_delay=0.0, on_hold=None, debug=False):
        require(type(authority) is Authority and type(journal) is Journal, "invalid_request")
        require(type(ttl) is int and 1 <= ttl <= 300 and (veto is None or callable(veto)), "invalid_request")
        require(type(lease) in (int, float) and 1 <= lease <= 86400, "invalid_request")
        require(type(readback_attempts) is int and 1 <= readback_attempts <= 10, "invalid_request")
        require(type(readback_delay) in (int, float) and 0 <= readback_delay <= 30, "invalid_request")
        require(on_hold is None or callable(on_hold), "invalid_request")
        self._engine = engine
        self._policy = policy if type(policy) is DisclosurePolicy else DisclosurePolicy(policy)
        self._authority = authority
        self._journal = journal
        self._veto = veto
        self._ttl = ttl
        self._lease = float(lease)
        self._attempts = readback_attempts
        self._delay = float(readback_delay)
        self._on_hold = on_hold
        self._debug = bool(debug)
        pid = os.getpid()
        self._owner = "|".join((_node(), str(pid), _start_time(pid) or "?", secrets.token_hex(8)))
        if sink is None:
            mapping = {}
        elif type(sink) is dict:
            mapping = dict(sink)
        else:
            mapping = {sink.recipient:sink}
        require(all(name(k) and k == s.recipient for k,s in mapping.items()), "recipient")
        self._sinks = MappingProxyType(mapping)
        self._plans = WeakKeyDictionary()
        self._lock = RLock()

    # Diagnostics ----------------------------------------------------------------------

    def _fail(self, exc, stage, message):
        """Convert any failure to a Hold that carries a fixed reason code."""
        if isinstance(exc, Hold):
            reason = exc.reason
        else:
            if self._debug:
                raise exc
            reason = "internal"
        if self._on_hold is not None:
            try:
                self._on_hold(reason, stage)
            except Exception:
                pass
        return Hold(message, reason)

    # Planning -------------------------------------------------------------------------

    def _project(self, fact, intent):
        policy = self._engine.policy
        require(policy.require_schema and policy.require_approval and policy.require_release_check, "detector")
        value = _format(fact)
        require(policy.rules.get(fact.binding.role) == "retain", "detector")
        data = {"value":value}
        result = self._engine.protect_json(data, schema={"value":fact.binding.role}, principal=intent.principal)
        try:
            require(result.allowed and result.require().encode() == canonical(data), "detector")
            require(len(result.audit.actions)==1 and result.audit.actions[0].action=="retain", "detector")
            return data
        finally:
            if result.session is not None:
                result.session.close()

    def _derive(self, intent):
        require(type(intent) is Intent, "invalid_request")
        intent.validate()
        rev, grant, contract, facts = self._authority.resolve(intent,self._policy)
        if contract.recipe == "project":
            body = self._project(facts[0],intent)
        else:
            values = [f.value for f in facts]
            if contract.recipe == "equal":
                matched = values[0] == values[1]
            else:
                require(contract.recipe=="within" and values[1]<=values[2], "evidence")
                matched = values[1]<=values[0]<=values[2]
            body = {"decision":matched}
            if contract.output!="local":
                # The detector may veto a closed literal. It cannot confer permission.
                require(not self._engine.inspect("true" if matched else "false"), "detector")
        if self._veto is not None:
            require(self._veto(intent,contract.label) is False, "veto")
        if contract.output=="local":
            payload = canonical(body)
        else:
            self._sink(intent.recipient)
            payload = envelope(intent.recipient,grant.ticket,body)
        return rev, grant, contract, body, payload

    def _build(self, intent):
        rev, grant, contract, body, payload = self._derive(intent)
        if contract.output == "local":
            # A local computation earns no remote delivery and needs no history.
            generation = 0
        else:
            generation = self._journal.preview(self._policy,intent,grant,contract.label)
        self._authority.confirm(intent,self._policy,rev)
        return (_Plan(intent,rev,grant.revision,self._policy.fingerprint,generation,fingerprint(payload)),
                grant, contract, body, payload)

    def _sink(self, recipient):
        sink = self._sinks.get(recipient)
        require(sink is not None and sink.recipient==recipient, "recipient")
        return sink

    def _sweep(self):
        now = time.monotonic()
        for h, (_, deadline) in list(self._plans.items()):
            if deadline <= now:
                self._plans.pop(h, None)

    def prepare(self, intent: Intent) -> Handle:
        try:
            with self._lock, self._authority.locked():
                plan, *_ = self._build(intent)
                handle = Handle()
                self._sweep()
                require(len(self._plans)<1024, "capacity")
                self._plans[handle] = (plan,time.monotonic()+self._ttl)
                return handle
        except Exception as e:
            failure = self._fail(e, "prepare", "No authorised operation")
        raise failure

    # Use ------------------------------------------------------------------------------

    def use(self, handle: Handle) -> Outcome:
        """Consume the handle even on refusal. Never repeat an uncertain operation."""
        try:
            with self._lock, self._authority.locked():
                require(type(handle) is Handle and handle in self._plans, "invalid_handle")
                prior, deadline = self._plans.pop(handle)
                intent = prior.intent
                require(time.monotonic()<deadline, "expired_plan")
                plan, grant, contract, body, payload = self._build(intent)
                require(prior==plan, "stale_plan")

                def live():
                    require(time.monotonic()<deadline, "expired_plan")
                    self._authority.confirm(intent,self._policy,prior.revision)

                if contract.output=="local":
                    live()
                    return Outcome("local",body["decision"])
                sink = self._sink(intent.recipient)
                reservation = Reservation(intent.tenant,intent.operation,intent.subject,intent.recipient,
                                          contract.label,grant.ticket,prior.digest,
                                          fingerprint(canonical(body)),prior.generation,prior.policy)
                self._journal.reserve(self._policy,intent,grant,reservation,live,
                                      self._owner,time.time()+self._lease)
                try:
                    # Nothing has left. Wrapping happens under the reservation. Then re-read
                    # operands, invoke every veto and compare the actual wire bytes.
                    final = sink.wrap(payload)
                    require(type(final) is bytes and 0 < len(final) <= 1 << 20, "recipient")
                    rev, current, rule, _, expected = self._derive(intent)
                    require(rev == prior.revision and current == grant and rule == contract, "stale_plan")
                    require(expected == payload and self._sink(intent.recipient) is sink, "recipient")
                    unwrap = getattr(sink, "unwrap", None)
                    if unwrap is None:
                        require(final == expected, "recipient")
                    else:
                        # A transport framing must give back exactly the approved envelope.
                        inner = unwrap(final)
                        require(type(inner) is bytes and inner == expected, "recipient")
                    require(self._journal.pending(intent.tenant, intent.operation)
                            == self._journal.seal(reservation), "state_disagreement")
                    live()
                except BaseException:
                    # No transport call was entered. This is a certain local non-send.
                    self._journal.transition(reservation,"unsent",owner=self._owner)
                    raise
                ack = self._receive(sink,final,reservation)
            # Readback runs outside both locks so a slow provider cannot block revocation.
            return self._settle(sink,ack,reservation)
        except Exception as e:
            failure = self._fail(e, "use", "Operation blocked or pending. Check the journal before any retry")
        # An I/O failure after a durable reservation can leave it pending.
        raise failure

    def _receive(self, sink, final, r):
        try:
            ack = sink.receive(final)
        except BaseException as e:
            self._journal.transition(r,"uncertain",owner=self._owner)
            if not isinstance(e, Exception):
                raise
            return None
        if ack is None:
            self._journal.transition(r,"uncertain",owner=self._owner)
            return None
        if ack is not NOT_SENT and (type(ack) is not Receipt or not self._journal.matches(r, ack)):
            self._journal.transition(r,"disabled",owner=self._owner,reason="receipt_disagreement")
            raise Hold("Receipt disagreement", "receipt_disagreement")
        return ack

    def _readback(self, sink, ticket):
        actual = None
        for attempt in range(self._attempts):
            if attempt and self._delay:
                time.sleep(self._delay)
            actual = sink.readback(ticket)
            if actual is not None:
                break
        return actual

    def _settle(self, sink, ack, r):
        if ack is None:
            return Outcome("uncertain")
        try:
            actual = self._readback(sink, r.ticket)
        except Exception:
            self._journal.transition(r,"uncertain",owner=self._owner)
            return Outcome("uncertain")
        if ack is NOT_SENT and actual is None:
            self._journal.transition(r,"unsent",owner=self._owner)
            return Outcome("unsent")
        if ack is not NOT_SENT and actual is None:
            # A positive receipt that is not yet observable. Keep the charge and reconcile.
            self._journal.transition(r,"uncertain",owner=self._owner)
            return Outcome("uncertain")
        if (type(actual) is not Receipt or not self._journal.matches(r, actual) or ack is NOT_SENT
                or sink.recipient != r.recipient):
            self._journal.transition(r,"disabled",owner=self._owner,reason="state_disagreement")
            raise Hold("State disagreement", "state_disagreement")
        self._journal.transition(r,"settled",owner=self._owner)
        return Outcome("settled")

    # Recovery -------------------------------------------------------------------------

    def reconcile(self, tenant: str, operation: str) -> Outcome:
        """Privileged readback only. Absence cannot clear a charge or trigger a retry.

        A reservation still leased by a live worker is not touched (``in_flight``).
        A reservation whose owner is certainly gone, or whose lease expired, is
        reconciled. Readback absence then marks it ``uncertain`` and keeps the charge.
        """
        try:
            with self._lock, self._authority.locked():
                r = self._journal.pending(tenant,operation)
                lease = self._journal.lease(tenant,operation)
                if lease.state == "reserved" and lease.expires > time.time() and _owner_alive(lease.owner):
                    raise Hold("Operation in flight", "in_flight")
                sink = self._sink(r.recipient)
            actual = self._readback(sink, r.ticket)
            with self._lock, self._authority.locked():
                if actual is None:
                    if lease.state == "reserved":
                        self._journal.transition(r,"uncertain",reconciliation=True)
                    return Outcome("uncertain")
                if type(actual) is not Receipt or not self._journal.matches(r, actual) or sink.recipient!=r.recipient:
                    self._journal.transition(r,"disabled",reconciliation=True,reason="state_disagreement")
                    raise Hold("State disagreement", "state_disagreement")
                self._journal.transition(r,"settled",reconciliation=True)
                return Outcome("settled")
        except Exception as e:
            failure = self._fail(e, "reconcile", "Cannot reconcile this operation")
        raise failure

    def reconcile_all(self):
        """Attempt reconciliation of every pending operation for this gateway's sinks.

        Returns ``{(tenant, operation): status_or_reason}``. Never retries a delivery.
        """
        results = {}
        for tenant, operation, _ in self._journal.pending_operations():
            try:
                results[(tenant, operation)] = self.reconcile(tenant, operation).status
            except Hold as e:
                results[(tenant, operation)] = e.reason
        return results


def _make_owner() -> str:
    return f"{_node()}|{os.getpid()}|{_start_time(os.getpid()) or '?'}|{secrets.token_hex(8)}"


class ActionNotSent(Exception):
    """Raise inside ``ActionBudgetGate.execute`` only when an action certainly did not leave."""


class ActionBudgetGate:
    """Ergonomic cumulative-exposure gate for arbitrary AI agent tool calls or APIs.

    Enforces per-subject, per-observer-pool call caps, distinct label caps, and
    ``deny_together`` label combinations across sessions using a durable :class:`Journal`.
    Pre-charges before calling ``action_fn`` and preserves the charge if execution
    fails with an uncertain exception.
    """

    def __init__(self, policy, journal: Journal, *, lease: float = 60.0):
        from .contracts import ActionBudgetPolicy

        require(isinstance(policy, (DisclosurePolicy, ActionBudgetPolicy)), "invalid_request")
        require(type(journal) is Journal, "invalid_request")
        require(type(lease) in (int, float) and lease > 0, "invalid_request")
        self._policy = policy
        self._journal = journal
        self._lease = float(lease)
        self._owner = _make_owner()

    def preview(
        self,
        *,
        tenant: str,
        subject: str,
        recipient: str,
        label: str,
        operation: str,
        ticket: str | None = None,
    ) -> int:
        """Dry-run check whether an action is allowed under current cumulative history."""
        from .authority import Grant

        require(self._policy.visibility == "calls", "policy")
        t = ticket if ticket is not None else secrets.token_hex(16)
        intent = Intent(tenant, subject, "default", "agent", "action", "budget", recipient, operation)
        intent.validate()
        grant = Grant(intent, 1, self._policy.revision, 0, 2**52, (), t)
        return self._journal.preview(self._policy, intent, grant, label)

    def execute(
        self,
        *,
        tenant: str,
        subject: str,
        recipient: str,
        label: str,
        operation: str,
        action_fn,
        ticket: str | None = None,
    ):
        """Reserve budget durably, invoke ``action_fn()`` once, and settle or retain charge."""
        from .authority import Grant

        require(callable(action_fn), "invalid_request")
        require(self._policy.visibility == "calls", "policy")
        t = ticket if ticket is not None else secrets.token_hex(16)
        intent = Intent(tenant, subject, "default", "agent", "action", "budget", recipient, operation)
        intent.validate()
        grant = Grant(intent, 1, self._policy.revision, 0, 2**52, (), t)
        gen = self._journal.preview(self._policy, intent, grant, label)
        res = Reservation(
            tenant,
            operation,
            subject,
            recipient,
            label,
            t,
            fingerprint(canonical({"op": operation, "label": label, "to": recipient})),
            fingerprint(canonical({"state": "executed"})),
            gen,
            self._policy.fingerprint,
        )
        self._journal.reserve(
            self._policy,
            intent,
            grant,
            res,
            lambda: None,
            owner=self._owner,
            lease=time.time() + self._lease,
        )
        try:
            value = action_fn()
        except ActionNotSent:
            self._journal.transition(res, "unsent", owner=self._owner)
            raise
        except BaseException:
            self._journal.transition(res, "uncertain", owner=self._owner)
            raise
        self._journal.transition(res, "settled", owner=self._owner)
        return value
