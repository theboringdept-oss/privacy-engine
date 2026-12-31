"""Audience map checks. The host knows the real topology; this only rejects contradictions."""
from __future__ import annotations

from ..contracts import ActionBudgetPolicy, DisclosurePolicy
from ...types import InvalidPolicy


def check_audiences(policy: DisclosurePolicy | ActionBudgetPolicy, endpoints: dict) -> None:
    """Validate a disclosure policy against the host's physical endpoint map.

    ``endpoints`` maps each policy recipient name to the canonical identity of the
    destination that actually receives the bytes, for example a provider account
    and endpoint URL, after following redirects, proxies and shared inboxes.

    Raises :class:`InvalidPolicy` if:

    * a policy recipient has no endpoint, or an endpoint is not in the policy;
    * two recipient names reach the same destination but declare different
      audiences (equal names are not identity, and neither are unequal ones);
    * a destination identity is empty or not a string.
    """
    if not isinstance(policy, (DisclosurePolicy, ActionBudgetPolicy)) or type(endpoints) is not dict:
        raise InvalidPolicy("Expected a disclosure policy and an endpoint map")
    if set(endpoints) != set(policy.audiences):
        raise InvalidPolicy("Every recipient needs exactly one declared endpoint")
    seen = {}
    for recipient, destination in endpoints.items():
        if type(destination) is not str or not destination.strip():
            raise InvalidPolicy("Invalid endpoint identity")
        key = destination.strip().casefold().rstrip("/")
        audience = frozenset(policy.audiences[recipient])
        if key in seen and seen[key] != audience:
            raise InvalidPolicy("Aliased endpoint with inconsistent audiences")
        seen[key] = audience
