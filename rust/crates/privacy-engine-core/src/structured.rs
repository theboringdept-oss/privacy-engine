//! Recursive JSON and OpenAI/Anthropic chat message protection with session vaulting.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::engine::{protect_with_options, ProtectOptions};
use crate::regional::Region;
use crate::rules::RuleMode;
use crate::vault::{PolicyPreset, SessionVault};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone)]
pub struct StructuredOutcome {
    pub allowed: bool,
    pub reason: &'static str,
    pub masked_count: usize,
}

/// Recursively protect all string leaves of a `serde_json::Value` in place.
pub fn protect_json_value(
    value: &mut Value,
    preset: PolicyPreset,
    rule_mode: RuleMode,
    regions: &[Region],
    vault: Option<&mut SessionVault>,
) -> StructuredOutcome {
    let mut masked_count = 0usize;
    let mut v_opt = vault;
    let res = walk_value(value, preset, rule_mode, regions, &mut v_opt, &mut masked_count);
    match res {
        Ok(()) => StructuredOutcome {
            allowed: true,
            reason: "checked",
            masked_count,
        },
        Err(reason) => StructuredOutcome {
            allowed: false,
            reason,
            masked_count,
        },
    }
}

fn walk_value(
    val: &mut Value,
    preset: PolicyPreset,
    rule_mode: RuleMode,
    regions: &[Region],
    vault: &mut Option<&mut SessionVault>,
    masked_count: &mut usize,
) -> Result<(), &'static str> {
    match val {
        Value::String(s) => {
            let opts = ProtectOptions {
                preset,
                rule_mode,
                regions,
                neural_findings: &[],
            };
            let pr = protect_with_options(s, opts, vault.as_deref_mut());
            if !pr.allowed {
                return Err(pr.reason);
            }
            *masked_count += pr.masked_ranges.len();
            *s = pr.output;
            Ok(())
        }
        Value::Array(items) => {
            for item in items.iter_mut() {
                walk_value(item, preset, rule_mode, regions, vault, masked_count)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (_k, v) in map.iter_mut() {
                walk_value(v, preset, rule_mode, regions, vault, masked_count)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Protect a sequence of chat messages using a shared `SessionVault` for consistent pseudonymisation.
pub fn protect_messages(
    messages: &[ChatMessage],
    preset: PolicyPreset,
    rule_mode: RuleMode,
    regions: &[Region],
    vault: &mut SessionVault,
) -> Result<Vec<ChatMessage>, &'static str> {
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let opts = ProtectOptions {
            preset,
            rule_mode,
            regions,
            neural_findings: &[],
        };
        let pr = protect_with_options(&msg.content, opts, Some(vault));
        if !pr.allowed {
            return Err(pr.reason);
        }
        out.push(ChatMessage {
            role: msg.role.clone(),
            content: pr.output,
        });
    }
    Ok(out)
}
