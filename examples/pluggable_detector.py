"""Attaching a custom callable detector to PrivacyEngine."""

import re

from privacy_engine import CallableDetector, Finding, Policy, PrivacyEngine


def detect_badge_ids(text: str):
    for m in re.finditer(r"\bBADGE-\d{6}\b", text):
        yield Finding(m.start(), m.end(), "badge_id", 1.0)


def main():
    policy = Policy.preset(
        "llm",
        custom=["badge_id"],
        privacy_policy={
            **Policy.preset("llm").rules,
            "badge_id": "remove",
        },
    )
    detector = CallableDetector("badge_detector", detect_badge_ids)
    engine = PrivacyEngine(policy=policy, detectors=[detector])
    result = engine.protect("Visitor entered using BADGE-482910 at lobby desk.")
    try:
        print(result.require())
    finally:
        result.session.close()


if __name__ == "__main__":
    main()
