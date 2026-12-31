"""Opt-in regional identifier packs (us, uk, eu, sg) with checksum validation."""

from privacy_engine import Policy, PrivacyEngine


def main():
    lines = [
        "Order 81234567",
        "US SSN 123-45-6789",
        "UK NHS 943 476 5919",
        "EU IBAN DE89 3704 0044 0532 0130 00",
        "SG NRIC S1234567D",
    ]
    sample = "\n".join(lines)

    global_engine = PrivacyEngine()
    res_global = global_engine.protect(sample)
    print("=== Global default (regions=()) ===")
    print(res_global.require())
    res_global.session.close()

    regional_policy = Policy.preset("redact", regions=["us", "uk", "eu", "sg"])
    regional_engine = PrivacyEngine(policy=regional_policy)
    res_reg = regional_engine.protect(sample)
    print("=== With us/uk/eu/sg packs ===")
    print(res_reg.require())
    res_reg.session.close()


if __name__ == "__main__":
    main()
