//! Opt-in regional identifier packs with checksum validation (`us`, `uk`, `eu`, `sg`).
//!
//! Global English mode enables no regional pack by default so region-specific
//! shapes (e.g. bare 8-digit IDs) cannot collide with general phone/order tokens.

use once_cell::sync::Lazy;
use regex::Regex;

use crate::decode::CompactFinding;
use crate::taxonomy::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Region {
    Us,
    Uk,
    Eu,
    Sg,
}

impl Region {
    pub fn parse(code: &str) -> Option<Self> {
        match code.trim().to_ascii_lowercase().as_str() {
            "us" | "usa" => Some(Region::Us),
            "uk" | "gb" => Some(Region::Uk),
            "eu" => Some(Region::Eu),
            "sg" | "sgp" => Some(Region::Sg),
            _ => None,
        }
    }
}

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn prev_char(s: &str, idx: usize) -> Option<char> {
    s[..idx].chars().next_back()
}

#[inline]
fn next_char(s: &str, idx: usize) -> Option<char> {
    s[idx..].chars().next()
}

#[inline]
fn digit_bounded(s: &str, a: usize, b: usize) -> bool {
    !prev_char(s, a).is_some_and(|c| c.is_ascii_digit())
        && !next_char(s, b).is_some_and(|c| c.is_ascii_digit())
}

#[inline]
fn word_bounded(s: &str, a: usize, b: usize) -> bool {
    !prev_char(s, a).is_some_and(is_word_char) && !next_char(s, b).is_some_and(is_word_char)
}

#[inline]
fn phone_bounded(s: &str, a: usize, b: usize) -> bool {
    !prev_char(s, a).is_some_and(|c| is_word_char(c) || c == '@')
        && !next_char(s, b).is_some_and(|c| c.is_ascii_digit())
}

pub fn valid_ssn(area: &str, group: &str, serial: &str) -> bool {
    let (Ok(a), Ok(g), Ok(s)) = (area.parse::<u32>(), group.parse::<u32>(), serial.parse::<u32>())
    else {
        return false;
    };
    if a == 0 || a == 666 || a >= 900 {
        return false;
    }
    g != 0 && s != 0
}

pub fn valid_aba(digits: &str) -> bool {
    let b = digits.as_bytes();
    if b.len() != 9 || !b.iter().all(|x| x.is_ascii_digit()) {
        return false;
    }
    let d = |i: usize| (b[i] - b'0') as u32;
    let sum = 3 * (d(0) + d(3) + d(6)) + 7 * (d(1) + d(4) + d(7)) + (d(2) + d(5) + d(8));
    sum % 10 == 0
}

pub fn valid_nhs(digits: &str) -> bool {
    let b = digits.as_bytes();
    if b.len() != 10 || !b.iter().all(|x| x.is_ascii_digit()) {
        return false;
    }
    let total: u32 = (0..9).map(|i| ((b[i] - b'0') as u32) * (10 - i as u32)).sum();
    let rem = 11 - (total % 11);
    let check = match rem {
        11 => 0,
        10 => return false,
        v => v,
    };
    check == (b[9] - b'0') as u32
}

pub fn valid_iban(raw: &str) -> bool {
    let s: String = raw
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .map(|c| c.to_ascii_uppercase())
        .collect();
    let b = s.as_bytes();
    if !(15..=34).contains(&b.len())
        || !b[0].is_ascii_alphabetic()
        || !b[1].is_ascii_alphabetic()
        || !b[2].is_ascii_digit()
        || !b[3].is_ascii_digit()
    {
        return false;
    }
    let mut rem: u32 = 0;
    for &ch in b[4..].iter().chain(b[..4].iter()) {
        if ch.is_ascii_digit() {
            rem = (rem * 10 + (ch - b'0') as u32) % 97;
        } else if ch.is_ascii_uppercase() {
            let val = (ch - b'A' + 10) as u32;
            rem = (rem * 100 + val) % 97;
        } else {
            return false;
        }
    }
    rem == 1
}

pub fn valid_nric(prefix: char, digits: &str, check: char) -> bool {
    const WEIGHTS: [u32; 7] = [2, 7, 6, 5, 4, 3, 2];
    const ST: &[u8] = b"JZIHGFEDCBA";
    const FG: &[u8] = b"XWUTRQPNMLK";
    const M: &[u8] = b"XWUTRQPNJLK";
    let b = digits.as_bytes();
    if b.len() != 7 || !b.iter().all(|x| x.is_ascii_digit()) {
        return false;
    }
    let p = prefix.to_ascii_uppercase();
    let mut total: u32 = b
        .iter()
        .zip(WEIGHTS.iter())
        .map(|(&ch, &w)| ((ch - b'0') as u32) * w)
        .sum();
    if p == 'T' || p == 'G' {
        total += 4;
    } else if p == 'M' {
        total += 3;
    }
    let idx = (total % 11) as usize;
    let c = check.to_ascii_uppercase() as u8;
    match p {
        'S' | 'T' => c == ST[idx],
        'F' | 'G' => c == FG[idx],
        'M' => c == M[idx],
        _ => false,
    }
}

struct RegionalRegexes {
    us_ssn: Regex,
    us_itin: Regex,
    us_phone: Regex,
    us_zip4: Regex,
    us_aba: Regex,
    uk_nino: Regex,
    uk_nhs: Regex,
    uk_nhs_cue: Regex,
    uk_postcode: Regex,
    uk_phone: Regex,
    eu_iban: Regex,
    eu_vat: Regex,
    sg_nric: Regex,
    sg_uen: Regex,
    sg_phone: Regex,
    sg_postal: Regex,
}

static REG: Lazy<RegionalRegexes> = Lazy::new(|| RegionalRegexes {
    us_ssn: Regex::new(r"(\d{3})-(\d{2})-(\d{4})").unwrap(),
    us_itin: Regex::new(r"(9\d{2})-([7-9]\d)-(\d{4})").unwrap(),
    us_phone: Regex::new(
        r"(?:\+?1[ .\-]?)?\([2-9]\d{2}\)[ .\-]?[2-9]\d{2}[ .\-]\d{4}|(?:\+?1[ .\-])[2-9]\d{2}[ .\-][2-9]\d{2}[ .\-]\d{4}",
    )
    .unwrap(),
    us_zip4: Regex::new(r"\d{5}-\d{4}").unwrap(),
    us_aba: Regex::new(r"(?i)(?:aba|routing)(?:[ _-]?(?:number|no\.?|#|code))?[ \t]*[:=#]?[ \t]*(\d{9})").unwrap(),
    uk_nino: Regex::new(
        r"(?i)([A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z])[ \-]?(\d{2})[ \-]?(\d{2})[ \-]?(\d{2})[ \-]?([A-D])",
    )
    .unwrap(),
    uk_nhs: Regex::new(r"(\d{3})[ \-]?(\d{3})[ \-]?(\d{4})").unwrap(),
    uk_nhs_cue: Regex::new(
        r"(?i)nhs(?:[ _-]?(?:number|no\.?|#|id))?[ \t]*[:=#]?[ \t]*(\d{3}[ \-]?\d{3}[ \-]?\d{4})",
    )
    .unwrap(),
    uk_postcode: Regex::new(r"(?i)(?:[A-Z]{1,2}\d[A-Z\d]?|GIR)[ ]?\d[ABD-HJLNP-UW-Z]{2}").unwrap(),
    uk_phone: Regex::new(
        r"(?:\+44[ .\-]?(?:\(0\)[ .\-]?)?\d{2,4}[ .\-]?\d{3,4}[ .\-]?\d{3,4}|07\d{3}[ .\-]?\d{6})",
    )
    .unwrap(),
    eu_iban: Regex::new(r"\b([A-Z]{2}\d{2})(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b").unwrap(),
    eu_vat: Regex::new(
        r"(?:DE\d{9}|FR[A-Z0-9]{2}\d{9}|IT\d{11}|ES[A-Z0-9]\d{7}[A-Z0-9]|NL\d{9}B\d{2}|BE[01]\d{9}|ATU\d{8}|PL\d{10}|SE\d{12}|IE\d[A-Z0-9]\d{5}[A-Z]{1,2})",
    )
    .unwrap(),
    sg_nric: Regex::new(
        r"(?i)([STFGM])[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?([A-Z])",
    )
    .unwrap(),
    sg_uen: Regex::new(r"(?i)(?:\d{8,9}[A-Z]|[STFR]\d\d[A-Z]{2}\d{4}[A-Z])").unwrap(),
    sg_phone: Regex::new(
        r"(?:\+?65[ .\-]?|\(65\)[ .\-]?)[3689]\d{3}[ .\-]?\d{4}|[3689]\d{3}[ \-]\d{4}",
    )
    .unwrap(),
    sg_postal: Regex::new(r"(?i)Singapore (\d{6})").unwrap(),
});

const UK_NINO_INVALID: [&str; 7] = ["BG", "GB", "NK", "KN", "TN", "NT", "ZZ"];

#[inline]
fn push_reg(out: &mut Vec<CompactFinding>, a: usize, b: usize, cat: u8, conf: f32) {
    out.push(CompactFinding::new(
        a as u32,
        b as u32,
        cat,
        conf,
        ORIGIN_REGIONAL,
        role_of_id(cat),
        0.0,
        0.0,
    ));
}

/// Append findings from all enabled regional packs into `out`.
pub fn scan_regions_into(text: &str, regions: &[Region], out: &mut Vec<CompactFinding>) {
    if regions.is_empty() {
        return;
    }
    let r = &*REG;
    for &region in regions {
        match region {
            Region::Us => {
                for caps in r.us_ssn.captures_iter(text) {
                    let m = caps.get(0).unwrap();
                    if digit_bounded(text, m.start(), m.end()) {
                        let conf = if valid_ssn(&caps[1], &caps[2], &caps[3]) { 0.99 } else { 0.85 };
                        push_reg(out, m.start(), m.end(), CAT_NATIONAL_ID, conf);
                    }
                }
                for m in r.us_itin.find_iter(text) {
                    if digit_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_TAX_ID, 0.96);
                    }
                }
                for m in r.us_phone.find_iter(text) {
                    if phone_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_PHONE, 0.97);
                    }
                }
                for m in r.us_zip4.find_iter(text) {
                    if digit_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_POSTAL_CODE, 0.88);
                    }
                }
                for caps in r.us_aba.captures_iter(text) {
                    let km = caps.get(0).unwrap();
                    let vm = caps.get(1).unwrap();
                    if !prev_char(text, km.start()).is_some_and(|c| is_word_char(c) || c == '@')
                        && !next_char(text, vm.end()).is_some_and(|c| c.is_ascii_digit())
                    {
                        let conf = if valid_aba(vm.as_str()) { 0.99 } else { 0.85 };
                        push_reg(out, vm.start(), vm.end(), CAT_BANK_ACCOUNT, conf);
                    }
                }
            }
            Region::Uk => {
                for caps in r.uk_nino.captures_iter(text) {
                    let m = caps.get(0).unwrap();
                    if word_bounded(text, m.start(), m.end()) {
                        let pre = caps[1].to_ascii_uppercase();
                        if !UK_NINO_INVALID.contains(&pre.as_str()) {
                            push_reg(out, m.start(), m.end(), CAT_NATIONAL_ID, 0.97);
                        }
                    }
                }
                let mut cued = Vec::new();
                for caps in r.uk_nhs_cue.captures_iter(text) {
                    let km = caps.get(0).unwrap();
                    let vm = caps.get(1).unwrap();
                    if !prev_char(text, km.start()).is_some_and(|c| is_word_char(c) || c == '@')
                        && !next_char(text, vm.end()).is_some_and(|c| c.is_ascii_digit())
                    {
                        let digits: String = vm.as_str().chars().filter(|c| c.is_ascii_digit()).collect();
                        let conf = if valid_nhs(&digits) { 0.99 } else { 0.88 };
                        cued.push((vm.start(), vm.end()));
                        push_reg(out, vm.start(), vm.end(), CAT_NATIONAL_ID, conf);
                    }
                }
                for caps in r.uk_nhs.captures_iter(text) {
                    let m = caps.get(0).unwrap();
                    let span = (m.start(), m.end());
                    if cued.contains(&span) || !digit_bounded(text, span.0, span.1) {
                        continue;
                    }
                    let raw = m.as_str();
                    if raw.contains(' ') || raw.contains('-') {
                        let digits = format!("{}{}{}", &caps[1], &caps[2], &caps[3]);
                        if valid_nhs(&digits) {
                            push_reg(out, span.0, span.1, CAT_NATIONAL_ID, 0.95);
                        }
                    }
                }
                for m in r.uk_postcode.find_iter(text) {
                    if word_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_POSTAL_CODE, 0.96);
                    }
                }
                for m in r.uk_phone.find_iter(text) {
                    if phone_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_PHONE, 0.97);
                    }
                }
            }
            Region::Eu => {
                for m in r.eu_iban.find_iter(text) {
                    let compact_len = m.as_str().bytes().filter(|b| !b.is_ascii_whitespace()).count();
                    if (15..=34).contains(&compact_len) {
                        let conf = if valid_iban(m.as_str()) { 0.995 } else { 0.85 };
                        push_reg(out, m.start(), m.end(), CAT_BANK_ACCOUNT, conf);
                    }
                }
                for m in r.eu_vat.find_iter(text) {
                    if word_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_TAX_ID, 0.95);
                    }
                }
            }
            Region::Sg => {
                for caps in r.sg_nric.captures_iter(text) {
                    let m = caps.get(0).unwrap();
                    if word_bounded(text, m.start(), m.end()) {
                        let pre = caps[1].chars().next().unwrap();
                        let digits = format!(
                            "{}{}{}{}{}{}{}",
                            &caps[2], &caps[3], &caps[4], &caps[5], &caps[6], &caps[7], &caps[8]
                        );
                        let chk = caps[9].chars().next().unwrap();
                        let conf = if valid_nric(pre, &digits, chk) { 0.99 } else { 0.85 };
                        push_reg(out, m.start(), m.end(), CAT_NATIONAL_ID, conf);
                    }
                }
                for m in r.sg_uen.find_iter(text) {
                    if word_bounded(text, m.start(), m.end()) {
                        push_reg(out, m.start(), m.end(), CAT_REG_ID, 0.95);
                    }
                }
                for m in r.sg_phone.find_iter(text) {
                    if word_bounded(text, m.start(), m.end()) && !next_char(text, m.end()).is_some_and(|c| c.is_ascii_digit()) {
                        push_reg(out, m.start(), m.end(), CAT_PHONE, 0.97);
                    }
                }
                for caps in r.sg_postal.captures_iter(text) {
                    let vm = caps.get(1).unwrap();
                    if !next_char(text, vm.end()).is_some_and(|c| c.is_ascii_digit()) {
                        push_reg(out, vm.start(), vm.end(), CAT_POSTAL_CODE, 0.98);
                    }
                }
            }
        }
    }
}
