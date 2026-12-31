"""Reference host components. Optional, standard library only, no network client.

These are starting points for the host responsibilities listed in
``docs/HOST_INTEGRATION.md``. They are deliberately small and auditable. They do not
replace an organisation's identity service, key management, or provider adapter.

* :class:`GrantSigner` and :class:`GrantStore` authenticate grants with HMAC and
  persist grants, revocations and revision high-water marks across restarts.
* :class:`ProtectedClock` is a wall clock that never moves backwards, even across
  restarts.
* :class:`SpoolSink` is a durable outbox sink with deterministic framing, ticket
  de-duplication and independent readback. A separate host dispatcher forwards it.
* :func:`check_audiences` rejects endpoint aliasing in a disclosure policy.
* :class:`Watermark`, :func:`backup`, :func:`save_identity` and :func:`load_identity`
  support journal custody and rollback detection.
"""
from .grants import GrantSigner, GrantStore, ProtectedClock
from .sinks import SpoolSink
from .audiences import check_audiences
from .custody import Watermark, backup, load_identity, open_journal, save_identity

__all__ = ["GrantSigner", "GrantStore", "ProtectedClock", "SpoolSink", "check_audiences",
           "Watermark", "backup", "load_identity", "open_journal", "save_identity"]
