//! Bit-for-bit Rust port of `privacy_engine/detectors/features.py` (`source-token-v1`).
//!
//! Uses `crc32fast` (hardware SIMD CRC-32 matching Python's `zlib.crc32`) and a
//! reusable contiguous `FeatureScratch` buffer to eliminate per-document allocations.

use once_cell::sync::Lazy;
use regex::Regex;

pub const VERSION: &str = "source-token-v1";
pub const LIMIT: usize = 160;
pub const STRIDE: usize = 128;
pub const GRAMS: usize = 8;
pub const SHAPES: usize = 28;
pub const WIDTH: usize = 1 + GRAMS + SHAPES; // 37
pub const LINK: [isize; 21] = [
    -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
];
const SYMBOLS: &[u8] = b"@+:/-.,#$%()|_";

// Matches Python's `re.compile(r"\w+|[^\w\s]")` (Unicode word chars or non-ws punct).
static TOK_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\w+|[^\w\s]").unwrap());

#[derive(Debug, Default)]
pub struct FeatureScratch {
    /// Byte spans `(start, end)` in input UTF-8 string.
    pub byte_spans: Vec<(usize, usize)>,
    /// Unicode code-point spans `(start, end)` matching Python string indices.
    pub char_spans: Vec<(usize, usize)>,
    /// Contiguous row-major feature matrix of shape `(n_tokens, WIDTH)`.
    pub matrix: Vec<i64>,
    key_buf: String,
    wrap_buf: String,
}

impl FeatureScratch {
    pub fn with_capacity(tokens: usize) -> Self {
        Self {
            byte_spans: Vec::with_capacity(tokens),
            char_spans: Vec::with_capacity(tokens),
            matrix: Vec::with_capacity(tokens * WIDTH),
            key_buf: String::with_capacity(64),
            wrap_buf: String::with_capacity(66),
        }
    }

    pub fn clear(&mut self) {
        self.byte_spans.clear();
        self.char_spans.clear();
        self.matrix.clear();
    }
}

/// Exact port of `RUN.sub("000000+", DIG.sub("0", text.casefold()))[:56]`.
#[inline]
fn write_semantic_key(token: &str, out: &mut String) {
    out.clear();
    let mut digit_run = 0usize;
    let mut chars_written = 0usize;
    let flush_digits = |run: &mut usize, dst: &mut String, written: &mut usize| {
        if *run >= 6 {
            for &b in b"000000+" {
                if *written >= 56 {
                    break;
                }
                dst.push(b as char);
                *written += 1;
            }
        } else {
            for _ in 0..*run {
                if *written >= 56 {
                    break;
                }
                dst.push('0');
                *written += 1;
            }
        }
        *run = 0;
    };

    // Note: Rust `to_lowercase()` matches Python `casefold()` for ASCII and almost all Latin;
    // handle sharp-s ('ß' -> "ss") explicitly for exact parity.
    for ch in token.chars() {
        if ch.is_ascii() {
            if ch.is_ascii_digit() {
                digit_run += 1;
            } else {
                if digit_run > 0 {
                    flush_digits(&mut digit_run, out, &mut chars_written);
                }
                if chars_written >= 56 {
                    return;
                }
                out.push((ch as u8).to_ascii_lowercase() as char);
                chars_written += 1;
            }
        } else if ch == 'ß' || ch == 'ẞ' {
            if digit_run > 0 {
                flush_digits(&mut digit_run, out, &mut chars_written);
            }
            for _ in 0..2 {
                if chars_written >= 56 {
                    return;
                }
                out.push('s');
                chars_written += 1;
            }
        } else if ch.is_numeric() && is_unicode_digit(ch) {
            digit_run += 1;
        } else {
            if digit_run > 0 {
                flush_digits(&mut digit_run, out, &mut chars_written);
            }
            for lc in ch.to_lowercase() {
                if chars_written >= 56 {
                    return;
                }
                out.push(lc);
                chars_written += 1;
            }
        }
    }
    if digit_run > 0 {
        flush_digits(&mut digit_run, out, &mut chars_written);
    }
}

#[inline]
fn is_unicode_digit(ch: char) -> bool {
    ch.is_ascii_digit() || ch.is_numeric()
}

#[inline]
fn is_python_decimal(ch: char) -> bool {
    ch.is_ascii_digit()
}

#[inline]
fn slice_chars(s: &str, start_idx: usize, count: usize) -> &str {
    let mut byte_start = 0usize;
    let mut seen = 0usize;
    for (bi, _) in s.char_indices() {
        if seen == start_idx {
            byte_start = bi;
            break;
        }
        seen += 1;
    }
    if seen < start_idx {
        return "";
    }
    let mut byte_end = s.len();
    let mut took = 0usize;
    for (bi, _) in s[byte_start..].char_indices() {
        if took == count {
            byte_end = byte_start + bi;
            break;
        }
        took += 1;
    }
    &s[byte_start..byte_end]
}

#[inline]
fn suffix_chars(s: &str, count: usize) -> &str {
    let total = s.chars().count();
    if count >= total {
        return s;
    }
    slice_chars(s, total - count, count)
}

#[inline]
fn is_title_py(t: &str) -> bool {
    let mut seen_cased = false;
    let mut prev_cased = false;
    for ch in t.chars() {
        let is_up = ch.is_uppercase();
        let is_lo = ch.is_lowercase();
        if is_up {
            if prev_cased {
                return false;
            }
            seen_cased = true;
            prev_cased = true;
        } else if is_lo {
            if !prev_cased {
                return false;
            }
            seen_cased = true;
            prev_cased = true;
        } else {
            prev_cased = false;
        }
    }
    seen_cased
}

#[inline]
fn is_lower_py(t: &str) -> bool {
    let mut seen_cased = false;
    for ch in t.chars() {
        if ch.is_uppercase() {
            return false;
        }
        if ch.is_lowercase() {
            seen_cased = true;
        }
    }
    seen_cased
}

#[inline]
fn is_upper_py(t: &str) -> bool {
    let mut seen_cased = false;
    for ch in t.chars() {
        if ch.is_lowercase() {
            return false;
        }
        if ch.is_uppercase() {
            seen_cased = true;
        }
    }
    seen_cased
}

/// Tokenize and encode `s` into `scratch` (reuses allocations across calls).
pub fn encode_into(s: &str, scratch: &mut FeatureScratch) {
    scratch.clear();
    let is_ascii = s.is_ascii();
    let mut char_cursor = 0usize;
    let mut byte_cursor = 0usize;

    for m in TOK_RE.find_iter(s) {
        let ba = m.start();
        let bb = m.end();
        scratch.byte_spans.push((ba, bb));
        if is_ascii {
            scratch.char_spans.push((ba, bb));
        } else {
            let ca = char_cursor + s[byte_cursor..ba].chars().count();
            let cb = ca + s[ba..bb].chars().count();
            scratch.char_spans.push((ca, cb));
            byte_cursor = bb;
            char_cursor = cb;
        }
    }

    let total = scratch.byte_spans.len();
    scratch.matrix.resize(total * WIDTH, 0);
    let mut left_byte = 0usize;
    let mut column: i64 = 0;

    for i in 0..total {
        let (a, b) = scratch.byte_spans[i];
        let t = &s[a..b];
        let prev = &s[left_byte..a];
        left_byte = b;
        let prev_chars = if is_ascii { prev.len() } else { prev.chars().count() };
        let t_chars = if is_ascii { t.len() } else { t.chars().count() };

        let has_nl = prev.contains('\n') || prev.contains('\r');
        let has_tab = prev.contains('\t');
        if has_nl {
            column = 0;
        } else if has_tab || prev_chars > 1 || t == "|" {
            column += 1;
        }

        write_semantic_key(t, &mut scratch.key_buf);
        let w = scratch.key_buf.as_str();
        let word = (crc32fast::hash(w.as_bytes()) & 0x7FFF_FFFF) as i64;

        scratch.wrap_buf.clear();
        scratch.wrap_buf.push('<');
        scratch.wrap_buf.push_str(w);
        scratch.wrap_buf.push('>');
        let wrapped = scratch.wrap_buf.as_str();

        let (g0, g1, g2, g3, g4, g5, g6, g7) = if w.is_ascii() {
            let wl = w.len();
            let xl = wrapped.len();
            (
                &w[..wl.min(1)],
                &w[..wl.min(2)],
                &wrapped[..xl.min(4)],
                &w[wl.saturating_sub(1)..],
                &w[wl.saturating_sub(2)..],
                &wrapped[xl.saturating_sub(4)..],
                &wrapped[..xl.min(5)],
                &wrapped[xl.saturating_sub(5)..],
            )
        } else {
            (
                slice_chars(w, 0, 1),
                slice_chars(w, 0, 2),
                slice_chars(wrapped, 0, 4),
                suffix_chars(w, 1),
                suffix_chars(w, 2),
                suffix_chars(wrapped, 4),
                slice_chars(wrapped, 0, 5),
                suffix_chars(wrapped, 5),
            )
        };

        let row = &mut scratch.matrix[i * WIDTH..(i + 1) * WIDTH];
        row[0] = word;
        row[1] = 1 + (crc32fast::hash(g0.as_bytes()) % 4095) as i64;
        row[2] = 1 + (crc32fast::hash(g1.as_bytes()) % 4095) as i64;
        row[3] = 1 + (crc32fast::hash(g2.as_bytes()) % 4095) as i64;
        row[4] = 1 + (crc32fast::hash(g3.as_bytes()) % 4095) as i64;
        row[5] = 1 + (crc32fast::hash(g4.as_bytes()) % 4095) as i64;
        row[6] = 1 + (crc32fast::hash(g5.as_bytes()) % 4095) as i64;
        row[7] = 1 + (crc32fast::hash(g6.as_bytes()) % 4095) as i64;
        row[8] = 1 + (crc32fast::hash(g7.as_bytes()) % 4095) as i64;

        let next_end = if is_ascii {
            (b + 2).min(s.len())
        } else {
            let mut e = s.len();
            let mut cnt = 0usize;
            for (bi, _) in s[b..].char_indices() {
                if cnt == 2 {
                    e = b + bi;
                    break;
                }
                cnt += 1;
            }
            e
        };

        let first_ch = t.chars().next().unwrap();
        let (is_alpha, is_dec, is_low, is_up, is_title, any_dec, any_alpha, not_alnum) =
            if t.is_ascii() {
                let bytes = t.as_bytes();
                let mut all_a = true;
                let mut all_d = true;
                let mut any_d = false;
                let mut any_a = false;
                let mut all_alnum = true;
                let mut seen_c = false;
                let mut all_l = true;
                let mut all_u = true;
                for &x in bytes {
                    let a = x.is_ascii_alphabetic();
                    let d = x.is_ascii_digit();
                    all_a &= a;
                    all_d &= d;
                    any_d |= d;
                    any_a |= a;
                    all_alnum &= a || d;
                    if a {
                        seen_c = true;
                        if x.is_ascii_uppercase() {
                            all_l = false;
                        } else {
                            all_u = false;
                        }
                    }
                }
                (
                    all_a,
                    all_d,
                    seen_c && all_l,
                    seen_c && all_u,
                    is_title_py(t),
                    any_d,
                    any_a,
                    !all_alnum,
                )
            } else {
                (
                    t.chars().all(|c| c.is_alphabetic()),
                    t.chars().all(is_python_decimal),
                    is_lower_py(t),
                    is_upper_py(t),
                    is_title_py(t),
                    t.chars().any(is_python_decimal),
                    t.chars().any(|c| c.is_alphabetic()),
                    !t.chars().all(|c| c.is_alphanumeric()),
                )
            };

        let sym_idx = if t_chars == 1 && first_ch.is_ascii() {
            SYMBOLS
                .iter()
                .position(|&x| x == first_ch as u8)
                .map(|idx| (idx + 1) as i64)
                .unwrap_or(0)
        } else {
            0
        };

        row[9] = is_alpha as i64;
        row[10] = is_dec as i64;
        row[11] = first_ch.is_uppercase() as i64;
        row[12] = is_low as i64;
        row[13] = is_up as i64;
        row[14] = is_title as i64;
        row[15] = any_dec as i64;
        row[16] = any_alpha as i64;
        row[17] = not_alnum as i64;
        row[18] = (!prev.is_empty()) as i64;
        row[19] = (i == 0 || has_nl) as i64;
        row[20] = (i == total - 1 || s[b..next_end].contains('\n')) as i64;
        row[21] = (has_tab || prev_chars > 1) as i64;
        row[22] = matches!(first_ch, '$' | '£' | '₹' | '€' | '¥') as i64;
        row[23] = (!t.is_ascii()) as i64;
        row[24] = column.min(5);
        row[25] = (t_chars as i64).min(24);
        row[26] = (prev_chars as i64).min(6);
        row[27] = (t_chars == 1) as i64;
        row[28] = (t_chars == 2) as i64;
        row[29] = (t_chars == 4) as i64;
        row[30] = (t_chars >= 7) as i64;
        row[31] = sym_idx;
        row[32] = (t == ":" || t == "=") as i64;
        row[33] = (t == "-" || t == "/" || t == ".") as i64;
        row[34] = (t == "|" || t == ";" || t == "•") as i64;
        row[35] = (t == "@" || t == "#") as i64;
        row[36] = (t == "[" || t == "]" || t == "{" || t == "}") as i64;
    }
}

pub fn windows(n: usize, limit: usize, stride: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    if n <= limit {
        return vec![(0, n)];
    }
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + limit <= n {
        out.push((i, i + limit));
        i += stride;
    }
    if out.last().map(|&(_, end)| end) != Some(n) {
        out.push((n - limit, n));
    }
    out
}
