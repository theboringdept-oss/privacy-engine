pub mod decode;
pub mod engine;
pub mod features;
pub mod normalize;
pub mod regional;
pub mod rules;
pub mod taxonomy;
pub mod vault;

#[cfg(feature = "json")]
pub mod structured;

#[cfg(feature = "sqlite")]
pub mod budget;

#[cfg(feature = "onnx")]
pub mod cascade;

#[cfg(feature = "onnx")]
pub mod onnx;

#[cfg(test)]
mod tests {
    use crate::decode::CompactFinding;
    use crate::engine::{protect_with_findings, protect_with_options, reconcile_sorted, ProtectOptions};
    use crate::features::{encode_into, windows, FeatureScratch, WIDTH};
    use crate::normalize::{normalize, NormalizeError};
    use crate::regional::{scan_regions_into, valid_aba, valid_iban, valid_nhs, valid_nric, valid_ssn, Region};
    use crate::rules::{luhn, scan_full_into, scan_high_precision_into, RuleMode};
    use crate::taxonomy::{
        CAT_CREDENTIAL, CAT_CREDIT_CARD, CAT_EMAIL, CAT_EMPLOYEE_ID, CAT_NATIONAL_ID,
        CAT_PERSON, ORIGIN_NEURAL,
    };
    #[cfg(feature = "onnx")]
    use crate::taxonomy::CAT_UNKNOWN;
    use crate::vault::{PolicyPreset, SessionVault, StreamRestorer};

    #[test]
    fn normalize_ascii_unicode_and_controls() {
        assert!(normalize("Hello Alice!").unwrap().is_identity());
        assert_eq!(normalize("Hello\x00World"), Err(NormalizeError::Controls));
        assert_eq!(normalize("Hi\u{202e}World"), Err(NormalizeError::Controls));
        let u = normalize("ﬁnancial notes — 2026").unwrap();
        assert!(!u.is_identity());
        assert!(u.as_str().starts_with("financial notes - 2026"));
    }

    #[test]
    fn rules_email_card_luhn_credential_and_stopword() {
        let mut hits: Vec<CompactFinding> = Vec::new();
        scan_high_precision_into(
            "Email alice@example.invalid Card 4111-1111-1111-1111 Key sk-abcdefghijklmnopqrstuv Employee ID: code",
            &mut hits,
        );
        let cats: Vec<u8> = hits.iter().map(|h| h.category).collect();
        assert!(cats.contains(&CAT_EMAIL));
        assert!(cats.contains(&CAT_CREDIT_CARD));
        assert!(cats.contains(&CAT_CREDENTIAL));
        assert!(!cats.contains(&CAT_EMPLOYEE_ID));
        assert!(luhn(b"4111111111111111"));
        assert!(!luhn(b"4111111111111112"));
    }

    #[test]
    fn rules_dev_secrets_and_full_case_sensitive_person() {
        let mut hp = Vec::new();
        scan_high_precision_into(
            "DB=postgres://admin:supersecret@db.internal:5432/app\nAPI_KEY=\"tok_live_1234567890\"",
            &mut hp,
        );
        let cred_hits = hp.iter().filter(|h| h.category == CAT_CREDENTIAL).count();
        assert!(cred_hits >= 2, "expected DB URI + .env secret, got {cred_hits}");

        let mut full = Vec::new();
        scan_full_into("Name: Alice Tan. Name is required for onboarding.", &mut full);
        let person_hits: Vec<&CompactFinding> = full.iter().filter(|h| h.category == CAT_PERSON).collect();
        assert_eq!(person_hits.len(), 1, "expected only capitalized Alice Tan");
        let s = "Name: Alice Tan. Name is required for onboarding.";
        assert_eq!(&s[person_hits[0].start as usize..person_hits[0].end as usize], "Alice Tan");
    }

    #[test]
    fn regional_validators_and_scanning() {
        assert!(valid_ssn("123", "45", "6789"));
        assert!(!valid_ssn("666", "45", "6789"));
        assert!(!valid_ssn("900", "45", "6789"));
        assert!(valid_aba("021000021"));
        assert!(!valid_aba("021000022"));
        assert!(valid_nhs("9434765919"));
        assert!(!valid_nhs("9434765910"));
        assert!(valid_iban("GB82 WEST 1234 5698 7654 32"));
        assert!(!valid_iban("GB82 WEST 1234 5698 7654 33"));
        assert!(valid_nric('S', "1234567", 'D'));
        assert!(!valid_nric('S', "1234567", 'A'));

        let mut hits = Vec::new();
        scan_regions_into(
            "NRIC S1234567D NHS 943 476 5919 SSN 123-45-6789 IBAN GB82 WEST 1234 5698 7654 32",
            &[Region::Sg, Region::Uk, Region::Us, Region::Eu],
            &mut hits,
        );
        assert!(hits.iter().filter(|h| h.category == CAT_NATIONAL_ID).count() >= 3);
    }

    #[test]
    fn presets_vault_and_stream_restorer() {
        let mut vault = SessionVault::new();
        let text = "Email alice@example.invalid and check card 4111-1111-1111-1111";
        let res = protect_with_options(
            text,
            ProtectOptions {
                preset: PolicyPreset::Llm,
                rule_mode: RuleMode::HighPrecision,
                regions: &[],
                neural_findings: &[],
            },
            Some(&mut vault),
        );
        assert!(res.allowed);
        assert!(res.output.contains("[[pe:email:1]]"));
        assert!(res.output.contains("[removed]"));
        assert!(!res.output.contains("alice@example.invalid"));

        // Split token across chunk boundaries + inject residual email
        let mut restorer = StreamRestorer::new(&vault);
        let mut rebuilt = String::new();
        rebuilt.push_str(&restorer.feed("Reply to [[p"));
        rebuilt.push_str(&restorer.feed("e:email:"));
        rebuilt.push_str(&restorer.feed("1]] not leak@example.invalid"));
        rebuilt.push_str(&restorer.flush());
        assert!(rebuilt.contains("alice@example.invalid"));
        assert!(!rebuilt.contains("leak@example.invalid"));
        assert!(rebuilt.contains("[removed]"));

        // Strict preset withholds unknown_sensitive (@-token)
        let strict_res = protect_with_options(
            "Internal ref foo@bar",
            ProtectOptions {
                preset: PolicyPreset::Strict,
                rule_mode: RuleMode::HighPrecision,
                regions: &[],
                neural_findings: &[],
            },
            None,
        );
        assert!(!strict_res.allowed);
        assert_eq!(strict_res.reason, "unknown_sensitive");
    }

    #[test]
    fn features_buffer_reuse_and_windows() {
        let mut sc = FeatureScratch::with_capacity(64);
        encode_into("Alpha 123456789 beta@example.invalid", &mut sc);
        let n1 = sc.char_spans.len();
        assert_eq!(sc.matrix.len(), n1 * WIDTH);
        let first_word = sc.matrix[0];
        encode_into("Alpha", &mut sc);
        assert_eq!(sc.char_spans.len(), 1);
        assert_eq!(sc.matrix[0], first_word);
        assert_eq!(windows(0, 160, 128), vec![]);
        assert_eq!(windows(100, 160, 128), vec![(0, 100)]);
        assert_eq!(windows(200, 160, 128), vec![(0, 160), (40, 200)]);
    }

    #[test]
    fn engine_propagation_and_pass2_barrier() {
        let res = protect_with_findings("Employee ID: Xu-42444. Verify Xu-42444.", &[]);
        assert!(res.allowed, "unexpected hold: {}", res.reason);
        assert!(!res.output.contains("Xu-42444"));

        let text2 = "Passport: P998877. Name: Ian. Check financial report.";
        let ian_start = text2.find("Ian").unwrap() as u32;
        let ian_finding = CompactFinding::new(ian_start, ian_start + 3, CAT_PERSON, 0.95, ORIGIN_NEURAL, 0, 0.0, 0.0);
        let res2 = protect_with_findings(text2, &[ian_finding]);
        assert!(res2.allowed, "unexpected hold: {}", res2.reason);
        assert!(!res2.output.contains("P998877"));
        assert!(!res2.output.contains("Ian"));
        assert!(res2.output.contains("financial"));

        let mut raw = vec![
            CompactFinding::new(0, 5, CAT_EMAIL, 0.9, 0, 2, 0.0, 0.0),
            CompactFinding::new(2, 7, CAT_CREDENTIAL, 0.96, 1, 4, 0.0, 0.0),
        ];
        let mut merged = Vec::new();
        reconcile_sorted(&mut raw, &mut merged);
        assert_eq!(merged.len(), 1);
        assert_eq!((merged[0].start, merged[0].end, merged[0].category), (0, 7, CAT_CREDENTIAL));
    }

    #[cfg(feature = "json")]
    #[test]
    fn structured_json_and_messages_protection() {
        use crate::structured::{protect_json_value, protect_messages, ChatMessage};
        let mut val = serde_json::json!({
            "user": "Reach bob@example.invalid",
            "nested": ["Card 4111-1111-1111-1111", 42]
        });
        let mut vault = SessionVault::new();
        let out = protect_json_value(&mut val, PolicyPreset::Llm, RuleMode::HighPrecision, &[], Some(&mut vault));
        assert!(out.allowed);
        assert!(val["user"].as_str().unwrap().contains("[[pe:email:1]]"));
        assert!(val["nested"][0].as_str().unwrap().contains("[removed]"));

        let msgs = vec![
            ChatMessage { role: "user".into(), content: "Email bob@example.invalid".into() },
            ChatMessage { role: "assistant".into(), content: "Got bob@example.invalid".into() },
        ];
        let safe = protect_messages(&msgs, PolicyPreset::Llm, RuleMode::HighPrecision, &[], &mut vault).unwrap();
        assert!(safe[0].content.contains("[[pe:email:1]]"));
        assert!(safe[1].content.contains("[[pe:email:1]]"));
    }

    #[cfg(feature = "sqlite")]
    #[test]
    fn action_budget_gate_overlap_deny_and_idempotency() {
        use std::collections::HashMap;
        use crate::budget::{ActionBudgetGate, BudgetPolicy, BudgetRequest};

        let mut audiences = HashMap::new();
        audiences.insert("partner_a".into(), vec!["shared_org".into()]);
        audiences.insert("partner_b".into(), vec!["shared_org".into()]);
        let policy = BudgetPolicy {
            revision: 1,
            max_calls: 2,
            max_labels: 2,
            audiences,
            deny_together: vec![vec!["salary".into(), "national_id".into()]],
        };
        let mut gate = ActionBudgetGate::open_in_memory(policy).unwrap();

        let d_unk = gate.reserve(&BudgetRequest {
            tenant: "t1".into(), subject: "s1".into(), recipient: "stranger".into(),
            label: "email".into(), operation: "op0".into(),
        }).unwrap();
        assert!(!d_unk.allowed);
        assert_eq!(d_unk.reason, "unknown_audience");

        let d1 = gate.reserve(&BudgetRequest {
            tenant: "t1".into(), subject: "s1".into(), recipient: "partner_a".into(),
            label: "salary".into(), operation: "op1".into(),
        }).unwrap();
        assert!(d1.allowed);

        // Duplicate operation rejected
        let d_dup = gate.reserve(&BudgetRequest {
            tenant: "t1".into(), subject: "s1".into(), recipient: "partner_a".into(),
            label: "salary".into(), operation: "op1".into(),
        }).unwrap();
        assert!(!d_dup.allowed);
        assert!(d_dup.reason.starts_with("duplicate_operation:"));

        // Overlapping audience blocks deny_together across partner_a & partner_b
        let d_pair = gate.reserve(&BudgetRequest {
            tenant: "t1".into(), subject: "s1".into(), recipient: "partner_b".into(),
            label: "national_id".into(), operation: "op2".into(),
        }).unwrap();
        assert!(!d_pair.allowed);
        assert!(d_pair.reason.starts_with("deny_together:"));

        let d2 = gate.reserve(&BudgetRequest {
            tenant: "t1".into(), subject: "s1".into(), recipient: "partner_b".into(),
            label: "email".into(), operation: "op3".into(),
        }).unwrap();
        assert!(d2.allowed);
        assert_eq!(d2.overlapping_audiences, vec!["shared_org".to_string()]);
        gate.commit("op3").unwrap();

        let d3 = gate.reserve(&BudgetRequest {
            tenant: "t1".into(), subject: "s1".into(), recipient: "partner_a".into(),
            label: "email".into(), operation: "op4".into(),
        }).unwrap();
        assert!(!d3.allowed);
        assert_eq!(d3.reason, "max_calls_exceeded");
    }

    #[test]
    fn rules_version_and_software_license_guards() {
        let mut hits: Vec<CompactFinding> = Vec::new();
        scan_high_precision_into(
            "Upgrade to version 3.14.2.1; licensed under the Apache License 2.0 and MIT License 1.0.",
            &mut hits,
        );
        assert!(
            hits.is_empty(),
            "expected zero HP false positives on version & software license, got {:?}",
            hits.iter().map(|h| (h.category, h.start, h.end)).collect::<Vec<_>>()
        );

        scan_high_precision_into(
            "Server 10.0.0.1 and IP: 203.0.113.10 with driver's license D1234567 and license number 884219.",
            &mut hits,
        );
        let net = hits.iter().filter(|h| h.category == crate::taxonomy::CAT_NETWORK_ADDR).count();
        let nid = hits.iter().filter(|h| h.category == CAT_NATIONAL_ID).count();
        assert_eq!(net, 2, "expected 2 real IPv4 hits, got {net}");
        assert_eq!(nid, 2, "expected 2 real license ID hits, got {nid}");
    }

    #[cfg(feature = "onnx")]
    #[test]
    fn cascade_should_escalate_rules() {
        use crate::cascade::{cascade_should_escalate, CascadeMerge};
        assert_eq!(CascadeMerge::parse("replace"), CascadeMerge::Replace);
        assert_eq!(CascadeMerge::parse("union"), CascadeMerge::Union);

        // Two Title-Case words no longer escalate at cap_run_trigger=3; three do.
        assert!(!cascade_should_escalate("Using Privacy Engine locally.", &[], 0.78, 0.80, 3));
        assert!(cascade_should_escalate("Contact Alice Marie Tan tomorrow.", &[], 0.78, 0.80, 3));
        assert!(!cascade_should_escalate("Contact Alice Marie Tan tomorrow.", &[], 0.78, 0.80, 0));

        // High-confidence normal Nano hit does not escalate even if risk is high.
        assert!(!cascade_should_escalate(
            "simple text",
            &[CompactFinding::new(0, 6, CAT_PERSON, 0.92, 2, 1, 0.85, 0.0)],
            0.78,
            0.80,
            3,
        ));
        // Borderline confidence + high risk escalates.
        assert!(cascade_should_escalate(
            "simple text",
            &[CompactFinding::new(0, 6, CAT_PERSON, 0.81, 2, 1, 0.82, 0.0)],
            0.78,
            0.80,
            3,
        ));
        // Unknown or < conf_cut always escalates.
        assert!(cascade_should_escalate(
            "simple text",
            &[CompactFinding::new(0, 6, CAT_UNKNOWN, 0.95, 5, 0, 0.0, 0.0)],
            0.78,
            0.80,
            3,
        ));
        assert!(cascade_should_escalate(
            "simple text",
            &[CompactFinding::new(0, 6, CAT_PERSON, 0.55, 2, 1, 0.1, 0.0)],
            0.78,
            0.80,
            3,
        ));
    }
}
