"""Layer 2: cumulative-exposure budgets across shared observer pools for agent tool calls."""

from pathlib import Path
from tempfile import TemporaryDirectory

from privacy_engine.disclosure import ActionBudgetGate, ActionBudgetPolicy, Hold, Journal


def main():
    policy = ActionBudgetPolicy({
        "revision": 1,
        "max_calls": 3,
        "max_labels": 2,
        "visibility": "calls",
        "audiences": {
            "crm_api": ["shared_warehouse", "crm_team"],
            "billing_api": ["shared_warehouse", "billing_team"],
        },
        "deny_together": [["bank_details", "home_address"]],
    })
    with TemporaryDirectory() as tmp:
        journal = Journal.create(Path(tmp) / "budget.sqlite", policy)
        gate = ActionBudgetGate(policy, journal)

        # Call 1 succeeds (records 'home_address' for shared_warehouse)
        r1 = gate.execute(
            tenant="acme",
            subject="user_42",
            recipient="crm_api",
            label="home_address",
            operation="op_1",
            action_fn=lambda: "crm_updated",
        )
        print("Call 1 (home_address -> crm_api):", r1)

        # Call 2 to a DIFFERENT API sharing 'shared_warehouse' is blocked by deny_together!
        try:
            gate.execute(
                tenant="acme",
                subject="user_42",
                recipient="billing_api",
                label="bank_details",
                operation="op_2",
                action_fn=lambda: "should_not_run",
            )
            raise AssertionError("Expected deny_together Hold")
        except Hold as exc:
            print(f"Call 2 (bank_details -> billing_api): BLOCKED ({exc.reason})")


if __name__ == "__main__":
    main()
