//! Reconciliation, intra-field propagation, masking, Pass-2 checks, and rayon batching.

use aho_corasick::{AhoCorasickBuilder, MatchKind};
use rayon::prelude::*;

use crate::decode::CompactFinding;
use crate::normalize::normalize;
use crate::regional::{scan_regions_into, Region};
use crate::rules::{scan_at_tokens_into, scan_high_precision_into, scan_rules_into, RuleMode};
use crate::taxonomy::{role_of_id, CAT_UNKNOWN, ORIGIN_REMEMBERED};
use crate::vault::{PolicyPreset, SessionVault};

#[derive(Debug, Clone)]
pub struct ProtectResult {
    pub allowed: bool,
    pub reason: &'static str,
    pub output: String,
    /// Byte spans `(start, end)` masked from the original text.
    pub masked_ranges: Vec<(usize, usize)>,
}

#[derive(Debug, Clone, Copy)]
pub struct ProtectOptions<'a> {
    pub preset: PolicyPreset,
    pub rule_mode: RuleMode,
    pub regions: &'a [Region],
    pub neural_findings: &'a [CompactFinding],
}

#[inline]
fn action_priority(cat: u8, preset: PolicyPreset) -> u8 {
    // Under LLM preset, remove=3 and pseudonymise=2; under Redact/Strict, everything removes (3).
    if preset.should_pseudonymise(cat) {
        2
    } else {
        3
    }
}

/// Reconcile overlapping findings (byte spans) under the given `PolicyPreset`.
pub fn reconcile_sorted_with_preset(
    findings: &mut [CompactFinding],
    preset: PolicyPreset,
    out: &mut Vec<CompactFinding>,
) {
    out.clear();
    if findings.is_empty() {
        return;
    }
    findings.sort_by(|x, y| {
        x.start
            .cmp(&y.start)
            .then_with(|| y.end.cmp(&x.end))
            .then_with(|| x.category.cmp(&y.category))
    });
    let mut start = findings[0].start;
    let mut end = findings[0].end;
    let mut best = findings[0];
    let mut best_key = (
        action_priority(best.category, preset),
        best.confidence.to_bits(),
        best.end - best.start,
        best.category,
    );

    for &f in &findings[1..] {
        if f.start >= end {
            best.start = start;
            best.end = end;
            out.push(best);
            start = f.start;
            end = f.end;
            best = f;
            best_key = (
                action_priority(f.category, preset),
                f.confidence.to_bits(),
                f.end - f.start,
                f.category,
            );
        } else {
            if f.end > end {
                end = f.end;
            }
            let key = (
                action_priority(f.category, preset),
                f.confidence.to_bits(),
                f.end - f.start,
                f.category,
            );
            if key > best_key {
                best = f;
                best_key = key;
            }
        }
    }
    best.start = start;
    best.end = end;
    out.push(best);
}

/// Reconcile overlapping findings (byte spans) under LLM `most_specific` policy.
pub fn reconcile_sorted(findings: &mut [CompactFinding], out: &mut Vec<CompactFinding>) {
    reconcile_sorted_with_preset(findings, PolicyPreset::Llm, out);
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn word_bounded_hit(haystack: &str, needle: &str, a: usize, b: usize) -> bool {
    let bytes = haystack.as_bytes();
    let nbytes = needle.as_bytes();
    let ok_l = !nbytes[0].is_ascii_alphanumeric() || a == 0 || !is_word_byte(bytes[a - 1]);
    let ok_r = !nbytes[nbytes.len() - 1].is_ascii_alphanumeric() || b >= bytes.len() || !is_word_byte(bytes[b]);
    ok_l && ok_r
}

fn propagate_intra_field(text: &str, findings: &mut Vec<CompactFinding>) {
    let mut patterns: Vec<String> = Vec::new();
    let mut cats: Vec<u8> = Vec::new();
    for f in findings.iter() {
        let raw = text[f.start as usize..f.end as usize].trim();
        if raw.len() >= 3 && raw.chars().any(|c| c.is_alphanumeric()) {
            let lower = raw.to_ascii_lowercase();
            if !patterns.contains(&lower) {
                patterns.push(lower);
                cats.push(f.category);
            }
        }
    }
    if patterns.is_empty() {
        return;
    }
    let Ok(ac) = AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .match_kind(MatchKind::LeftmostFirst)
        .build(&patterns)
    else {
        return;
    };
    let mut extras = Vec::new();
    for m in ac.find_iter(text) {
        let a = m.start();
        let b = m.end();
        let pid = m.pattern().as_usize();
        if !word_bounded_hit(text, &patterns[pid], a, b) {
            continue;
        }
        let overlaps = findings
            .iter()
            .chain(extras.iter())
            .any(|f| !(b <= f.start as usize || a >= f.end as usize));
        if !overlaps {
            let cat = cats[pid];
            extras.push(CompactFinding::new(
                a as u32,
                b as u32,
                cat,
                1.0,
                ORIGIN_REMEMBERED,
                role_of_id(cat),
                0.0,
                0.0,
            ));
        }
    }
    if !extras.is_empty() {
        findings.extend(extras);
        findings.sort_by_key(|f| f.start);
    }
}

fn barrier_into(len: usize, out: &mut String) {
    if len == 0 {
        return;
    }
    if len == 1 {
        out.push(';');
        return;
    }
    out.push(';');
    for _ in 0..(len - 2) {
        out.push(' ');
    }
    out.push(';');
}

fn contains_blocked(after: &str, blocked: &[&str]) -> bool {
    let mut pats = Vec::new();
    for &raw in blocked {
        let v = raw.trim();
        if v.len() >= 3 && v.chars().any(|c| c.is_alphanumeric()) {
            pats.push(v);
        }
    }
    if pats.is_empty() {
        return false;
    }
    let Ok(ac) = AhoCorasickBuilder::new()
        .ascii_case_insensitive(true)
        .build(&pats)
    else {
        return true;
    };
    for m in ac.find_iter(after) {
        if word_bounded_hit(after, pats[m.pattern().as_usize()], m.start(), m.end()) {
            return true;
        }
    }
    false
}

/// Protect a document using full Phase 5 options (policy preset, rule mode, regional packs, session vault).
pub fn protect_with_options(
    text: &str,
    opts: ProtectOptions<'_>,
    mut vault: Option<&mut SessionVault>,
) -> ProtectResult {
    let norm = match normalize(text) {
        Ok(n) => n,
        Err(_) => {
            return ProtectResult {
                allowed: false,
                reason: "controls",
                output: String::new(),
                masked_ranges: Vec::new(),
            };
        }
    };
    let s = norm.as_str();
    let mut raw_hits: Vec<CompactFinding> = Vec::with_capacity(opts.neural_findings.len() + 8);
    scan_rules_into(s, opts.rule_mode, &mut raw_hits);
    scan_regions_into(s, opts.regions, &mut raw_hits);
    raw_hits.extend_from_slice(opts.neural_findings);
    let mut at_hits = Vec::new();
    scan_at_tokens_into(s, &raw_hits, &mut at_hits);
    raw_hits.extend(at_hits);

    let mut merged = Vec::with_capacity(raw_hits.len());
    reconcile_sorted_with_preset(&mut raw_hits, opts.preset, &mut merged);

    // Map spans back to original text bytes when normalized != borrowed.
    if !norm.is_identity() {
        for f in &mut merged {
            let (oa, ob) = norm.to_original_bytes(f.start as usize, f.end as usize);
            f.start = oa as u32;
            f.end = ob as u32;
        }
        if merged.len() > 1 {
            let mut remapped = Vec::with_capacity(merged.len());
            reconcile_sorted_with_preset(&mut merged, opts.preset, &mut remapped);
            merged = remapped;
        }
    }
    propagate_intra_field(text, &mut merged);

    if opts.preset.withhold_unknown() && merged.iter().any(|f| f.category == CAT_UNKNOWN) {
        return ProtectResult {
            allowed: false,
            reason: "unknown_sensitive",
            output: String::new(),
            masked_ranges: Vec::new(),
        };
    }

    if merged.is_empty() {
        return ProtectResult {
            allowed: true,
            reason: "checked",
            output: text.to_owned(),
            masked_ranges: Vec::new(),
        };
    }

    let mut out = String::with_capacity(text.len() + merged.len() * 16);
    let mut vis = String::with_capacity(text.len());
    let mut blocked: Vec<&str> = Vec::with_capacity(merged.len());
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(merged.len());
    let mut last = 0usize;

    for f in &merged {
        let a = f.start as usize;
        let b = f.end as usize;
        out.push_str(&text[last..a]);
        vis.push_str(&text[last..a]);
        let orig = &text[a..b];
        blocked.push(orig);
        ranges.push((a, b));
        if opts.preset.should_pseudonymise(f.category) {
            if let Some(v) = vault.as_deref_mut() {
                out.push_str(&v.issue(f.category, orig));
            } else {
                out.push_str("[removed]");
            }
        } else {
            out.push_str("[removed]");
        }
        barrier_into(b - a, &mut vis);
        last = b;
    }
    out.push_str(&text[last..]);
    vis.push_str(&text[last..]);

    // Pass 2: deterministic high-precision + regional + `@`-token checks only (never RuleMode::Full or neural).
    if let Ok(vis_norm) = normalize(&vis) {
        let mut p2 = Vec::new();
        scan_high_precision_into(vis_norm.as_str(), &mut p2);
        scan_regions_into(vis_norm.as_str(), opts.regions, &mut p2);
        let mut p2_at = Vec::new();
        scan_at_tokens_into(vis_norm.as_str(), &p2, &mut p2_at);
        if !p2.is_empty() || !p2_at.is_empty() {
            return ProtectResult {
                allowed: false,
                reason: "egress",
                output: String::new(),
                masked_ranges: Vec::new(),
            };
        }
    } else {
        return ProtectResult {
            allowed: false,
            reason: "controls",
            output: String::new(),
            masked_ranges: Vec::new(),
        };
    }

    if contains_blocked(&out, &blocked) {
        return ProtectResult {
            allowed: false,
            reason: "egress",
            output: String::new(),
            masked_ranges: Vec::new(),
        };
    }

    ProtectResult {
        allowed: true,
        reason: "checked",
        output: out,
        masked_ranges: ranges,
    }
}

/// Protect a document given optional precomputed neural findings (UTF-8 byte spans in normalized text).
pub fn protect_with_findings(text: &str, neural_findings: &[CompactFinding]) -> ProtectResult {
    protect_with_options(
        text,
        ProtectOptions {
            preset: PolicyPreset::Llm,
            rule_mode: RuleMode::HighPrecision,
            regions: &[],
            neural_findings,
        },
        None,
    )
}

/// Protect a batch of texts in parallel using `rayon`.
pub fn protect_rules_batch(texts: &[String]) -> Vec<ProtectResult> {
    texts.par_iter().map(|t| protect_with_findings(t, &[])).collect()
}
