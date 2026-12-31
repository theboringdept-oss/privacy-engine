//! Zero-allocation ASCII fast-path and offset-mapped Unicode normalization.

use unicode_normalization::UnicodeNormalization;

pub const MAX_CHARS: usize = 32_768;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalizeError {
    UnsupportedText,
    Controls,
    UnsupportedNormalisation,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormalizedText<'a> {
    Borrowed(&'a str),
    Owned {
        text: String,
        /// Byte start offsets in the original string per normalized char (len = text.chars().count()).
        byte_starts: Vec<u32>,
        /// Byte end offsets in the original string per normalized char.
        byte_ends: Vec<u32>,
    },
}

impl<'a> NormalizedText<'a> {
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            NormalizedText::Borrowed(s) => s,
            NormalizedText::Owned { text, .. } => text.as_str(),
        }
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        matches!(self, NormalizedText::Borrowed(_))
    }

    /// Map a UTF-8 byte interval `[b0, b1)` in normalized text back to original UTF-8 bytes.
    #[inline]
    pub fn to_original_bytes(&self, b0: usize, b1: usize) -> (usize, usize) {
        match self {
            NormalizedText::Borrowed(_) => (b0, b1),
            NormalizedText::Owned {
                text,
                byte_starts,
                byte_ends,
            } => {
                let c0 = text[..b0].chars().count();
                let c1 = c0 + text[b0..b1].chars().count();
                if c1 == 0 || c1 > byte_starts.len() || c0 >= c1 {
                    return (b0, b1);
                }
                (byte_starts[c0] as usize, byte_ends[c1 - 1] as usize)
            }
        }
    }
}

#[inline]
fn is_bidi_or_sep(c: char) -> bool {
    matches!(
        c,
        '\u{061c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}'
    )
}

#[inline]
fn is_joiner(c: char) -> bool {
    matches!(c, '\u{200c}' | '\u{200d}' | '\u{fe0e}' | '\u{fe0f}')
}

#[inline]
fn is_dash(c: char) -> bool {
    matches!(c, '\u{2013}' | '\u{2014}' | '\u{2212}' | '\u{2010}' | '\u{2011}')
}

#[inline]
fn is_control_non_ws(c: char) -> bool {
    c.is_control() && c != '\t' && c != '\r' && c != '\n'
}

/// Fast single-pass ASCII control check (zero allocation).
#[inline]
pub fn ascii_check(text: &str) -> Result<bool, NormalizeError> {
    if !text.is_ascii() {
        return Ok(false);
    }
    if text.len() > MAX_CHARS {
        return Err(NormalizeError::UnsupportedText);
    }
    for &b in text.as_bytes() {
        // C0 controls except \t (9), \n (10), \r (13), plus DEL (127).
        if b == 0x7f || (b < 0x20 && b != b'\t' && b != b'\n' && b != b'\r') {
            return Err(NormalizeError::Controls);
        }
    }
    Ok(true)
}

/// Normalize text with zero allocation on clean ASCII inputs.
pub fn normalize<'a>(text: &'a str) -> Result<NormalizedText<'a>, NormalizeError> {
    if text.is_ascii() {
        ascii_check(text)?;
        return Ok(NormalizedText::Borrowed(text));
    }
    if text.chars().count() > MAX_CHARS {
        return Err(NormalizeError::UnsupportedText);
    }
    let mut out = String::with_capacity(text.len());
    let mut byte_starts = Vec::with_capacity(text.len());
    let mut byte_ends = Vec::with_capacity(text.len());
    let mut identity = true;

    for (b_idx, ch) in text.char_indices() {
        let b_end = b_idx + ch.len_utf8();
        if ch == '\t' || ch == '\r' || ch == '\n' {
            out.push(ch);
            byte_starts.push(b_idx as u32);
            byte_ends.push(b_end as u32);
            continue;
        }
        if is_bidi_or_sep(ch) || is_control_non_ws(ch) {
            return Err(NormalizeError::Controls);
        }
        if is_joiner(ch) {
            if byte_ends.is_empty() {
                return Err(NormalizeError::UnsupportedNormalisation);
            }
            if let Some(last) = byte_ends.last_mut() {
                *last = b_end as u32;
            }
            identity = false;
            continue;
        }
        let mut produced = 0usize;
        for piece in ch.nfkc() {
            if is_control_non_ws(piece) || is_bidi_or_sep(piece) {
                return Err(NormalizeError::Controls);
            }
            let mapped = if is_dash(piece) { '-' } else { piece };
            if mapped != ch || produced > 0 {
                identity = false;
            }
            out.push(mapped);
            byte_starts.push(b_idx as u32);
            byte_ends.push(b_end as u32);
            produced += 1;
        }
        if produced == 0 {
            return Err(NormalizeError::UnsupportedNormalisation);
        }
    }
    if identity && out == text {
        Ok(NormalizedText::Borrowed(text))
    } else {
        Ok(NormalizedText::Owned {
            text: out,
            byte_starts,
            byte_ends,
        })
    }
}
