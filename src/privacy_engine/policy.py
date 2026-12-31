"""Strict, data-only policy with developer presets. No executable policy rules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
from pathlib import Path
from types import MappingProxyType

from .taxonomy import CATEGORIES
from .types import Action, InvalidPolicy, name

ACTIONS = ("remove", "pseudonymise", "generalise", "withhold", "retain")
CONFLICT_POLICIES = ("most_specific", "withhold")
RULE_MODES = ("auto", "full", "high_precision")
SUPPORTED_REGIONS = frozenset(("sg", "us", "uk", "eu"))

_LLM_PSEUDONYMISE = frozenset((
    "person",
    "organisation",
    "email",
    "phone",
    "username",
    "account_reference",
))

DEFAULT = {k: "remove" for k in CATEGORIES[1:]}
DEFAULT["unknown_sensitive"] = "withhold"


def _mapping(pairs):
    result = {}
    for key, value in pairs:
        if not name(key) or key in result:
            raise InvalidPolicy("Invalid or duplicate policy key")
        result[key] = value
    return result


def _read(path):
    # JSON is a YAML subset and requires no optional dependency.
    try:
        with Path(path).open("rb") as f:
            raw = f.read(65537)
        if not 0 < len(raw) <= 65536:
            raise ValueError
        text = raw.decode("utf-8")
        if text.lstrip().startswith("{"):
            parsed = json.loads(text, object_pairs_hook=_mapping)
        else:
            import yaml
            from yaml.events import AliasEvent

            class Strict(yaml.SafeLoader):
                def compose_node(self, parent, index):
                    if self.check_event(AliasEvent) or self.peek_event().anchor is not None:
                        raise InvalidPolicy("Aliases disabled")
                    return super().compose_node(parent, index)

                def construct_mapping(self, node, deep=False):
                    return _mapping(
                        (self.construct_object(k, deep=deep), self.construct_object(v, deep=deep))
                        for k, v in node.value
                    )

            parsed = yaml.load(text, Loader=Strict)
        if type(parsed) is dict:
            return parsed
    except ImportError:
        raise InvalidPolicy("YAML requires the yaml extra (pip install privacy-engine[yaml]) or a JSON policy") from None
    except Exception:
        pass
    raise InvalidPolicy("Could not load local policy")


def _unique(seq):
    if (
        not isinstance(seq, (tuple, list, frozenset))
        or not all(map(name, seq))
        or len(set(seq)) != len(seq)
    ):
        raise InvalidPolicy("Invalid category list")
    return frozenset(seq)


@dataclass(frozen=True, slots=True, repr=False)
class Policy:
    """An immutable decision snapshot, fixed for a local session."""

    rules: Mapping[str, str]
    restore: frozenset[str]
    custom: frozenset[str]
    retain_floor: float
    allow_equal_context: bool
    require_schema: bool
    require_approval: bool = False
    require_release_check: bool = False
    protected_terms: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    regions: tuple[str, ...] = ()
    conflict_policy: str = "most_specific"
    rule_mode: str = "auto"

    @classmethod
    def preset(cls, preset_name: str, **overrides) -> Policy:
        """Build a validated developer preset: ``'llm'``, ``'redact'``, or ``'strict'``."""
        if preset_name == "llm":
            rules = {
                k: ("pseudonymise" if k in _LLM_PSEUDONYMISE else "remove")
                for k in CATEGORIES[1:]
            }
            spec = {
                "privacy_policy": rules,
                "restore": sorted(_LLM_PSEUDONYMISE),
                "regions": [],
                "conflict_policy": "most_specific",
                "rule_mode": "auto",
            }
        elif preset_name == "redact":
            rules = {k: "remove" for k in CATEGORIES[1:]}
            spec = {
                "privacy_policy": rules,
                "restore": [],
                "regions": [],
                "conflict_policy": "most_specific",
                "rule_mode": "auto",
            }
        elif preset_name == "strict":
            rules = dict(DEFAULT)
            spec = {
                "privacy_policy": rules,
                "restore": [],
                "regions": [],
                "conflict_policy": "withhold",
                "rule_mode": "auto",
            }
        else:
            raise InvalidPolicy("Unknown policy preset")
        if overrides:
            spec.update(overrides)
        return cls.parse(spec)

    @classmethod
    def parse(cls, source=None) -> Policy:
        if isinstance(source, cls):
            source = dict(
                privacy_policy=dict(source.rules),
                restore=sorted(source.restore),
                custom=sorted(source.custom),
                retain_floor=source.retain_floor,
                allow_equal_context=source.allow_equal_context,
                require_schema=source.require_schema,
                require_approval=source.require_approval,
                require_release_check=source.require_release_check,
                protected_terms=dict(source.protected_terms),
                regions=list(source.regions),
                conflict_policy=source.conflict_policy,
                rule_mode=source.rule_mode,
            )
        if source is None:
            return cls.preset("llm")
        if isinstance(source, (str, Path)):
            source = _read(source)
        allowed_keys = {
            "privacy_policy",
            "custom",
            "protected_terms",
            "regions",
            "restore",
            "retain_floor",
            "allow_equal_context",
            "require_schema",
            "require_approval",
            "require_release_check",
            "conflict_policy",
            "rule_mode",
        }
        if (
            not isinstance(source, Mapping)
            or "privacy_policy" not in source
            or (set(source) - allowed_keys)
        ):
            raise InvalidPolicy("Unsupported policy")
        custom = _unique(source.get("custom", ()))
        restore = _unique(source.get("restore", ()))
        if (
            custom.intersection(CATEGORIES)
            or len(custom) > 512
            or custom & {"text", "clear", "outside"}
        ):
            raise InvalidPolicy("Invalid custom category")
        given = source["privacy_policy"]
        if (
            not isinstance(given, Mapping)
            or not set(given) <= (set(CATEGORIES[1:]) | custom)
            or not all(type(v) is str and v in ACTIONS for v in given.values())
        ):
            raise InvalidPolicy("Unknown category or action")
        # Omitted categories in an explicit policy map stay fail-closed ("withhold").
        rules = {k: given.get(k, "withhold") for k in set(CATEGORIES[1:]) | custom}
        if rules["unknown_sensitive"] not in ("remove", "withhold"):
            raise InvalidPolicy("Unresolved sensitivity must be remove or withhold")
        if any(rules.get(k) != "pseudonymise" for k in restore):
            raise InvalidPolicy("Restoration requires a pseudonym")
        floor = source.get("retain_floor", 0.90)
        if type(floor) not in (float, int) or not 0 <= floor <= 1:
            raise InvalidPolicy("Invalid confidence")
        eq = source.get("allow_equal_context", False)
        structured = source.get("require_schema", False)
        approval = source.get("require_approval", False)
        if type(approval) is not bool or (approval and not structured):
            raise InvalidPolicy("Independent approval requires a closed schema")
        review = source.get("require_release_check", False)
        if type(review) is not bool or (review and not approval):
            raise InvalidPolicy("A complete release check requires independent field approval")
        if type(eq) is not bool or type(structured) is not bool:
            raise InvalidPolicy("Expected boolean")
        if "retain" in rules.values() and not (structured and approval and review):
            raise InvalidPolicy("Retention requires schema, source approval and final review")
        if eq and not (approval and review):
            raise InvalidPolicy("Equal-value exceptions require independent checks")
        raw_regions = source.get("regions", [])
        if raw_regions == "all":
            regions = frozenset(SUPPORTED_REGIONS)
        else:
            regions = _unique(raw_regions)
            if not regions <= SUPPORTED_REGIONS:
                raise InvalidPolicy("Unsupported regional identifier pack")
        conflict_policy = source.get("conflict_policy", "most_specific")
        if type(conflict_policy) is not str or conflict_policy not in CONFLICT_POLICIES:
            raise InvalidPolicy("Unsupported conflict policy")
        rule_mode = source.get("rule_mode", "auto")
        if type(rule_mode) is not str or rule_mode not in RULE_MODES:
            raise InvalidPolicy("Unsupported rule mode")
        terms = source.get("protected_terms", {})
        if type(terms) is not dict or not set(terms) <= set(rules):
            raise InvalidPolicy("Undeclared protected terminology")
        if any(
            type(v) not in (tuple, list)
            or not v
            or not all(type(t) is str and 1 <= len(t.strip()) <= 128 for t in v)
            for v in terms.values()
        ):
            raise InvalidPolicy("Invalid protected terminology")
        return cls(
            MappingProxyType(rules),
            restore,
            custom,
            float(floor),
            eq,
            structured,
            approval,
            review,
            MappingProxyType({k: tuple(v) for k, v in terms.items()}),
            tuple(sorted(regions)),
            conflict_policy,
            rule_mode,
        )

    def decide(self, entity):
        cat = entity.category
        action = self.rules.get(cat, "withhold")
        # Only the generic form of a more specific event may yield to a
        # contextual reading. A competing identifier still closes the gate.
        if action == "retain" and any(
            v not in {"date", "time", "currency", "money"} and self.rules.get(v) != "retain"
            for v in entity.alternatives
        ):
            action = "withhold"
        if action == "retain" and entity.confidence < self.retain_floor:
            action = "withhold"
        if action == "retain" and not any(
            f.category == cat and f.start == entity.start and f.end == entity.end
            for f in entity.evidence
        ):
            action = "withhold"
        return Action(entity, action)
