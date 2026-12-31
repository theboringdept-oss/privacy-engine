//! Policy presets, session-scoped pseudonymisation vault, and chunk-safe `StreamRestorer`.

use std::collections::HashMap;

use crate::rules::scan_high_precision_into;
use crate::taxonomy::{is_llm_pseudonymise, CATEGORIES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyPreset {
    Llm,
    Redact,
    Strict,
}

impl PolicyPreset {
    pub fn parse(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "redact" => PolicyPreset::Redact,
            "strict" => PolicyPreset::Strict,
            _ => PolicyPreset::Llm,
        }
    }

    pub fn should_pseudonymise(self, cat: u8) -> bool {
        matches!(self, PolicyPreset::Llm) && is_llm_pseudonymise(cat)
    }

    pub fn withhold_unknown(self) -> bool {
        matches!(self, PolicyPreset::Strict)
    }
}

/// Session-scoped vault mapping `[[pe:<cat>:<n>]]` tokens back to original values.
#[derive(Debug, Default, Clone)]
pub struct SessionVault {
    next_id: usize,
    by_token: HashMap<String, String>,
    by_value: HashMap<(u8, String), String>,
}

impl SessionVault {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_token_map(by_token: HashMap<String, String>) -> Self {
        Self {
            next_id: by_token.len(),
            by_token,
            by_value: HashMap::new(),
        }
    }

    pub fn issue(&mut self, cat: u8, original: &str) -> String {
        let key = (cat, original.to_owned());
        if let Some(tok) = self.by_value.get(&key) {
            return tok.clone();
        }
        self.next_id += 1;
        let cname = CATEGORIES.get(cat as usize).copied().unwrap_or("value");
        let token = format!("[[pe:{cname}:{}]]", self.next_id);
        self.by_value.insert(key, token.clone());
        self.by_token.insert(token.clone(), original.to_owned());
        token
    }

    pub fn lookup(&self, token: &str) -> Option<&str> {
        self.by_token.get(token).map(|s| s.as_str())
    }

    pub fn len(&self) -> usize {
        self.by_token.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_token.is_empty()
    }

    /// Restore issued `[[pe:...]]` tokens in `text`, re-masking any newly emitted PII.
    pub fn restore_text(&self, text: &str) -> String {
        let mut r = StreamRestorer::new(self);
        let mut out = r.feed(text);
        out.push_str(&r.flush());
        out
    }
}

fn mask_residual_pii(segment: &str) -> String {
    let mut hits = Vec::new();
    scan_high_precision_into(segment, &mut hits);
    if hits.is_empty() {
        return segment.to_owned();
    }
    hits.sort_by(|a, b| a.start.cmp(&b.start).then_with(|| b.end.cmp(&a.end)));
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(hits.len());
    for h in hits {
        let (a, b) = (h.start as usize, h.end as usize);
        if let Some(last) = merged.last_mut() {
            if a <= last.1 {
                if b > last.1 {
                    last.1 = b;
                }
                continue;
            }
        }
        merged.push((a, b));
    }
    let mut out = String::with_capacity(segment.len());
    let mut cursor = 0usize;
    for (a, b) in merged {
        out.push_str(&segment[cursor..a]);
        out.push_str("[removed]");
        cursor = b;
    }
    out.push_str(&segment[cursor..]);
    out
}

/// Chunk-safe streaming restorer buffering partial `[[pe:...]]` tokens across boundaries.
pub struct StreamRestorer<'a> {
    vault: &'a SessionVault,
    pending: String,
}

impl<'a> StreamRestorer<'a> {
    pub fn new(vault: &'a SessionVault) -> Self {
        Self {
            vault,
            pending: String::new(),
        }
    }

    pub fn feed(&mut self, chunk: &str) -> String {
        self.pending.push_str(chunk);
        let mut out = String::new();
        loop {
            if let Some(open_pos) = self.pending.find("[[pe:") {
                if open_pos > 0 {
                    let prefix = &self.pending[..open_pos];
                    out.push_str(&mask_residual_pii(prefix));
                }
                let rest = &self.pending[open_pos..];
                if let Some(close_rel) = rest.find("]]") {
                    let tok_end = close_rel + 2;
                    let token = &rest[..tok_end];
                    if let Some(val) = self.vault.lookup(token) {
                        out.push_str(val);
                    } else {
                        out.push_str("[removed]");
                    }
                    let remaining = self.pending[open_pos + tok_end..].to_owned();
                    self.pending = remaining;
                } else {
                    // Guard against unbounded malformed `[[pe:` stream without `]]`
                    if rest.len() > 128 {
                        out.push_str("[removed]");
                        self.pending.clear();
                    } else {
                        self.pending = rest.to_owned();
                    }
                    break;
                }
            } else {
                // Keep a short trailing suffix in case `[[pe:` is split across chunk boundaries.
                let mut hold = 0usize;
                for pat in ["[[pe", "[[p", "[[", "["] {
                    if self.pending.ends_with(pat) {
                        hold = pat.len();
                        break;
                    }
                }
                let emit_end = self.pending.len() - hold;
                if emit_end > 0 {
                    let seg = &self.pending[..emit_end];
                    out.push_str(&mask_residual_pii(seg));
                }
                let remaining = self.pending[emit_end..].to_owned();
                self.pending = remaining;
                break;
            }
        }
        out
    }

    pub fn flush(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let tail = std::mem::take(&mut self.pending);
        if tail.starts_with("[[pe:") {
            "[removed]".to_owned()
        } else {
            mask_residual_pii(&tail)
        }
    }
}
