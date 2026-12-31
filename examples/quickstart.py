"""3-line quickstart using global English rules and Policy.preset('llm')."""

from privacy_engine import PrivacyEngine


def main():
    engine = PrivacyEngine()
    sample = "Email alice@example.invalid about card 4111-1111-1111-1111."
    result = engine.protect(sample)
    try:
        print(result.require())
    finally:
        if result.session is not None:
            result.session.close()


if __name__ == "__main__":
    main()
