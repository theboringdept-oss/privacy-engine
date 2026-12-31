//! 3-stage confidence-gated cascade: `high_precision` rules -> fast `Nano` -> `Transformer`.
//!
//! Avoids running the heavier Transformer on documents that `Nano` already
//! handles with high confidence and no unmasked proper-noun / capitalized prose cues.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::decode::CompactFinding;
use crate::engine::{protect_with_options, ProtectOptions, ProtectResult};
use crate::features::FeatureScratch;
use crate::normalize::normalize;
use crate::onnx::NativeModel;
use crate::regional::Region;
use crate::rules::RuleMode;
use crate::taxonomy::CAT_UNKNOWN;
use crate::vault::{PolicyPreset, SessionVault};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CascadeMerge {
    /// Replace Nano findings with Transformer findings when escalated (cleaner prose).
    Replace,
    /// Union Nano and Transformer findings when escalated (opt-in max-recall mode).
    Union,
}

impl CascadeMerge {
    pub fn parse(s: &str) -> Self {
        if s.eq_ignore_ascii_case("union") {
            Self::Union
        } else {
            Self::Replace
        }
    }
}

/// Pure escalation predicate shared by `CascadeModel` and unit tests.
pub fn cascade_should_escalate(
    text: &str,
    nano_hits: &[CompactFinding],
    conf_cut: f32,
    risk_cut: f32,
    cap_run_trigger: usize,
) -> bool {
    // 1. Escalate only on uncertain/borderline or unknown Nano findings, not confident PII hits.
    for f in nano_hits {
        if f.category == CAT_UNKNOWN
            || f.confidence < conf_cut
            || (f.confidence < 0.85 && f.risk >= risk_cut)
        {
            return true;
        }
    }
    // 2. Optional mid-sentence Title-Case run not covered by Stage 2 (0 disables).
    if cap_run_trigger == 0 {
        return false;
    }
    let mut cap_run = 0usize;
    let mut first_word = true;
    for word in text.split_whitespace() {
        let clean = word.trim_matches(|c: char| !c.is_alphanumeric());
        if clean.is_empty() {
            continue;
        }
        let ptr = clean.as_ptr() as usize - text.as_ptr() as usize;
        let end = ptr + clean.len();
        let covered = nano_hits
            .iter()
            .any(|f| !(end <= f.start as usize || ptr >= f.end as usize));
        let is_title = !first_word
            && clean.len() >= 2
            && clean.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && clean.chars().skip(1).any(|c| c.is_ascii_lowercase());
        if is_title && !covered {
            cap_run += 1;
            if cap_run >= cap_run_trigger {
                return true;
            }
        } else {
            cap_run = 0;
        }
        first_word = word.ends_with('.') || word.ends_with('!') || word.ends_with('?');
    }
    false
}

pub struct CascadeModel {
    pub nano: NativeModel,
    pub transformer: NativeModel,
    /// Escalate when a Nano finding is `CAT_UNKNOWN`, has `confidence < conf_cut`,
    /// or has `confidence < 0.85 && risk >= risk_cut`.
    pub conf_cut: f32,
    pub risk_cut: f32,
    /// Number of consecutive uncovered mid-sentence Title-Case words that trigger escalation (0 disables).
    pub cap_run_trigger: usize,
    /// How to combine Stage 2 and Stage 3 findings when escalated.
    pub merge_mode: CascadeMerge,
    pub escalations: AtomicUsize,
    pub total_docs: AtomicUsize,
}

impl CascadeModel {
    pub fn new(nano: NativeModel, transformer: NativeModel, conf_cut: f32, risk_cut: f32) -> Self {
        Self {
            nano,
            transformer,
            conf_cut,
            risk_cut,
            cap_run_trigger: 3,
            merge_mode: CascadeMerge::Replace,
            escalations: AtomicUsize::new(0),
            total_docs: AtomicUsize::new(0),
        }
    }

    pub fn with_merge_mode(mut self, merge_mode: CascadeMerge) -> Self {
        self.merge_mode = merge_mode;
        self
    }

    pub fn with_cap_run(mut self, cap_run_trigger: usize) -> Self {
        self.cap_run_trigger = cap_run_trigger;
        self
    }

    pub fn escalation_rate(&self) -> f64 {
        let tot = self.total_docs.load(Ordering::Relaxed);
        if tot == 0 {
            0.0
        } else {
            self.escalations.load(Ordering::Relaxed) as f64 / tot as f64
        }
    }

    /// Decide whether Stage 3 (Transformer) should inspect this document.
    pub fn should_escalate(&self, text: &str, nano_hits: &[CompactFinding]) -> bool {
        cascade_should_escalate(text, nano_hits, self.conf_cut, self.risk_cut, self.cap_run_trigger)
    }

    pub fn protect(
        &self,
        text: &str,
        preset: PolicyPreset,
        regions: &[Region],
        scratch: &mut FeatureScratch,
        vault: Option<&mut SessionVault>,
    ) -> Result<ProtectResult, String> {
        let norm = match normalize(text) {
            Ok(n) => n,
            Err(_) => {
                return Ok(ProtectResult {
                    allowed: false,
                    reason: "controls",
                    output: String::new(),
                    masked_ranges: Vec::new(),
                });
            }
        };
        let s = norm.as_str();
        self.total_docs.fetch_add(1, Ordering::Relaxed);
        let mut findings = self.nano.detect(s, scratch)?;
        if self.should_escalate(s, &findings) {
            self.escalations.fetch_add(1, Ordering::Relaxed);
            let tf_hits = self.transformer.detect(s, scratch)?;
            match self.merge_mode {
                CascadeMerge::Replace => findings = tf_hits,
                CascadeMerge::Union => findings.extend(tf_hits),
            }
        }
        Ok(protect_with_options(
            text,
            ProtectOptions {
                preset,
                rule_mode: RuleMode::HighPrecision,
                regions,
                neural_findings: &findings,
            },
            vault,
        ))
    }
}
