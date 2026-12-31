//! Linear-time DFA rules with `RegexSet` prefilter and Rust boundary checks.
//!
//! No backtracking lookarounds: every boundary guard runs as an O(1) char/byte
//! check around the match span, guaranteeing strict linear-time scanning.

use once_cell::sync::Lazy;
use regex::{Regex, RegexSet};

use crate::decode::CompactFinding;
use crate::taxonomy::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleMode {
    HighPrecision,
    Full,
}

impl RuleMode {
    pub fn parse(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "full" => RuleMode::Full,
            _ => RuleMode::HighPrecision,
        }
    }
}

struct FormRule {
    cat: u8,
    re: Regex,
    /// Boundary kind checked on prev/next char.
    guard: Guard,
    strip_colon: bool,
    luhn_card: bool,
}

#[derive(Clone, Copy)]
enum Guard {
    Email,
    Card,
    Ipv4,
    Mac,
    Word,
    Url,
    Phone,
    Digit,
    AtHandle,
    Credential,
    Any,
}

#[inline]
fn is_local_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '.' | '!' | '#' | '$' | '%' | '&' | '\'' | '*' | '+' | '/' | '=' | '?' | '^' | '`' | '{' | '|' | '}' | '~' | '-')
}

#[inline]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn prev_char(s: &str, byte_idx: usize) -> Option<char> {
    s[..byte_idx].chars().next_back()
}

#[inline]
fn next_char(s: &str, byte_idx: usize) -> Option<char> {
    s[byte_idx..].chars().next()
}

#[inline]
pub fn luhn(digits: &[u8]) -> bool {
    let mut total = 0u32;
    for (i, &b) in digits.iter().rev().enumerate() {
        let mut d = (b - b'0') as u32;
        if i % 2 == 1 {
            d = if d > 4 { d * 2 - 9 } else { d * 2 };
        }
        total += d;
    }
    total % 10 == 0
}

fn check_guard(s: &str, a: usize, b: usize, guard: Guard) -> bool {
    let pc = prev_char(s, a);
    let nc = next_char(s, b);
    match guard {
        Guard::Email => !pc.is_some_and(is_local_char) && !nc.is_some_and(|c| is_word_char(c) || c == '-'),
        Guard::Card => {
            let ok_l = !pc.is_some_and(|c| c.is_ascii_digit());
            let ok_r = if let Some(c) = nc {
                if c.is_ascii_digit() {
                    false
                } else if c == ' ' || c == '-' {
                    !next_char(s, b + c.len_utf8()).is_some_and(|c2| c2.is_ascii_digit())
                } else {
                    true
                }
            } else {
                true
            };
            ok_l && ok_r
        }
        Guard::Ipv4 => {
            !pc.is_some_and(|c| is_word_char(c) || c == '.')
                && !nc.is_some_and(|c| is_word_char(c) || c == '.')
        }
        Guard::Mac => !pc.is_some_and(is_word_char) && !nc.is_some_and(is_word_char),
        Guard::Word => !pc.is_some_and(is_word_char) && !nc.is_some_and(is_word_char),
        Guard::Url => !pc.is_some_and(|c| is_word_char(c) || c == '@'),
        Guard::Phone => !pc.is_some_and(|c| is_word_char(c) || c == '@') && !nc.is_some_and(|c| c.is_ascii_digit()),
        Guard::Digit => !pc.is_some_and(|c| c.is_ascii_digit()) && !nc.is_some_and(|c| c.is_ascii_digit()),
        Guard::AtHandle => !pc.is_some_and(|c| is_word_char(c) || c == '@'),
        Guard::Credential => !pc.is_some_and(|c| is_word_char(c) || c == '-') && !nc.is_some_and(|c| is_word_char(c) || c == '-'),
        Guard::Any => true,
    }
}

const HP_PATTERNS: &[(u8, &str, Guard, bool, bool)] = &[
    // Email (standard, quoted, obfuscated)
    (CAT_EMAIL, r"(?i)[\w.!#$%&'*+/=?^`{|}~-]+@(?:[\w-]+\.)+[\w-]{2,}", Guard::Email, false, false),
    (CAT_EMAIL, r#"(?i)"[^"\r\n]{1,128}"@(?:[\w-]+\.)+[\w-]{2,}"#, Guard::Email, false, false),
    (CAT_EMAIL, r"(?i)[\w.+-]+(?:\s*[(\[{<]\s*at\s*[)\]}>]\s*[\w-]+(?:(?:\s*[(\[{<]\s*dot\s*[)\]}>]\s*|[ \t]+dot[ \t]+|\.)[\w-]+)+|[ \t]+at[ \t]+[\w-]+(?:(?:\s*[(\[{<]\s*dot\s*[)\]}>]\s*|[ \t]+dot[ \t]+)[\w-]+)+)", Guard::Email, false, false),
    // Credit card
    (CAT_CREDIT_CARD, r"\d(?:[ -]?\d){12,18}", Guard::Card, false, true),
    // Network addresses (IPv4, MAC, IPv6 full & compressed)
    (CAT_NETWORK_ADDR, r"(?:\d{1,3}\.){3}\d{1,3}", Guard::Ipv4, true, false),
    (CAT_NETWORK_ADDR, r"(?i)(?:[a-f\d]{2}[:-]){5}[a-f\d]{2}", Guard::Mac, true, false),
    (CAT_NETWORK_ADDR, r"(?i)(?:[a-f\d]{1,4}:){7}[a-f\d]{1,4}", Guard::Mac, true, false),
    (CAT_NETWORK_ADDR, r"(?i)(?:(?:[a-f\d]{1,4}:){1,6}(?::[a-f\d]{1,4}){1,6}|(?:[a-f\d]{1,4}:){1,7}:|::(?:[a-f\d]{1,4}:){0,6}[a-f\d]{1,4})(?:%[\w.-]{1,32})?", Guard::Ipv4, true, false),
    // URL
    (CAT_URL, r#"(?i)(?:https?://|www\.)[^\s<>"|]{2,320}"#, Guard::Url, false, false),
    // Phone
    (CAT_PHONE, r"(?:\+\d{1,3}[- ]?\(?\d{1,4}\)?[ .\-]?\d{2,5}[ .\-]?\d{3,5}(?:[ -]?\d{1,4})?|(?:\(\d{3}\)[.\- ]?|\d{3}[.\- ])\d{3}[. -]\d{4})", Guard::Phone, false, false),
    // SSN shape
    (CAT_NATIONAL_ID, r"\d{3}-\d\d-\d{4}", Guard::Digit, false, false),
    // IBAN shape
    (CAT_BANK_ACCOUNT, r"(?i)[A-Z]{2}\d\d(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?", Guard::Word, false, false),
    // @handle
    (CAT_USERNAME, r"@[\w.-]{2,50}", Guard::AtHandle, false, false),
    // Credentials without cue (JWT, AWS, Stripe/OpenAI, GitHub, Slack, DB URIs, PEM, .env)
    (CAT_CREDENTIAL, r"eyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]{5,}", Guard::Credential, false, false),
    (CAT_CREDENTIAL, r"(?:AKIA|ASIA)[0-9A-Z]{16}", Guard::Credential, false, false),
    (CAT_CREDENTIAL, r"(?i)(?:sk|pk|rk)-[\w-]{16,}", Guard::Credential, false, false),
    (CAT_CREDENTIAL, r"gh[pousr]_[A-Za-z0-9]{20,}", Guard::Credential, false, false),
    (CAT_CREDENTIAL, r"(?i)xox[abposr]-[\w-]{10,}", Guard::Credential, false, false),
    (CAT_CREDENTIAL, r"(?i)(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:@/]+:[^\s@/]+@[^\s]+", Guard::Any, false, false),
    (CAT_CREDENTIAL, r"-----BEGIN [A-Z ]{0,32}PRIVATE KEY-----(?:[^-]|-(?:[^-]|-(?:[^-]|-(?:[^-]|-[^E]))))*?(?:-----END [A-Z ]{0,32}PRIVATE KEY-----)?", Guard::Any, false, false),
    (CAT_CREDENTIAL, r#"(?m)^[A-Z0-9_]*(?:SECRET|TOKEN|API_KEY|PASSWORD|PRIVATE_KEY)\s*=\s*["']?[^\s"']{6,}["']?"#, Guard::Any, false, false),
];

const ID_STOP: &[&str] = &[
    "code", "number", "no", "no.", "num", "id", "identifier", "ref", "reference", "detail",
    "details", "info", "information", "type", "status", "required", "pending", "verified",
    "valid", "invalid", "unknown", "none", "is", "was", "are", "be", "the", "a", "an", "and",
    "or", "to", "for", "with", "from", "on", "at", "in", "of",
];

struct CueRule {
    cat: u8,
    re: Regex,
    check_id_stop: bool,
}

const HP_CUES_DEF: &[(u8, &str, &str, bool)] = &[
    (CAT_DOB, r"(?:date of birth|d\.?o\.?b\.?|birth(?: |-)?date|born(?: on)?|birthday)", r"(?:\d{1,4}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{1,4}|\d\d?(?:st|nd|rd|th)?[ \-](?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[, \-]+\d{2,4}|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[ \-]\d\d?(?:st|nd|rd|th)?[, \-]+\d{2,4})", false),
    (CAT_EMPLOYEE_ID, r"(?:employee|payroll|worker|staff|personnel|student|member|trainee|emp)(?:['’]s)?(?:[ _-]?(?:number|code|no\.?|id|identifier|ref(?:erence)?|num|#))", r"[a-z\d*#]+(?:[._/@-][a-z\d*#]+){0,6}", true),
    (CAT_TAX_ID, r"(?:(?:tax|gst|vat|payer) (?:id|number|identifier)|tin|itin)", r"[a-z\d*#]+(?:[._/@-][a-z\d*#]+){0,6}", true),
    (CAT_NATIONAL_ID, r"(?:national id(?:entity)?|identity card|id card|nric|fin|government id|licen[sc]e|driving licen[sc]e|driver['’]?s licen[sc]e|social security|ssn|work pass|birth certificate|singpass)(?: (?:number|id|no\.?|#))?", r"[a-z\d*#]+(?:[._/@-][a-z\d*#]+){0,6}", true),
    (CAT_PASSPORT, r"passport(?: number| no\.?| id)?", r"[a-z\d*#]+(?:[._/@-][a-z\d*#]+){0,6}", true),
    (CAT_BANK_ACCOUNT, r"(?:bank (?:acct|account)|payment account|paynow|account|a/c|acct|beneficiary account|savings account|routing number|iban)(?: (?:no\.?|number|id|#|code))?", r"(?:[a-z]{0,4}[- ]?)?[0-9x*](?:[.\- ]?[0-9x*]){3,33}", false),
    (CAT_CREDIT_CARD, r"(?:(?:(?:debit|credit|corporate) )?card(?: number| no\.?| #)?|pan)", r"(?:[a-z]{0,4}[- ]?)?[0-9x*](?:[.\- ]?[0-9x*]){3,33}", false),
    (CAT_CREDENTIAL, r"(?:cvc2?|cvv2?|card expiry|exp(?:iry)? date|otp|one.time (?:code|password)|pin|passcode|verification code|security code)", r"[\w\d/.-]{2,48}", false),
    (CAT_CREDENTIAL, r"(?:password|passwd|api[ _-]?key|recovery code|access[ _-]?(?:token|key)|client[ _-]?secret|private key|secret[ _-](?:key|code|token|value)|security answer)", r"[^\n\r|;\t]{1,174}", false),
    (CAT_CREDENTIAL, r"bearer", r"[^\s|;]{6,128}", false),
    (CAT_REG_ID, r"(?:uen|company (?:number|registration)|business registration)(?: no\.?| number)?", r"[a-z\d*#]+(?:[._/@-][a-z\d*#]+){0,6}", true),
];

const FULL_EXTRA_CUES_DEF: &[(u8, &str, &str, bool, bool)] = &[
    (CAT_POSTAL_CODE, r"(?:postal|zip|postcode)(?: code)?", r"[A-Z0-9][A-Z0-9 -]{2,10}", false, false),
    (CAT_ADDRESS, r"(?:(?:residential|mailing|home|delivery|billing|street|shipping|permanent) )?(?:address|lives? at|resides? at|deliver to)", r"[^\n\r|;]{6,120}", false, false),
    (CAT_PERSON, r"(?:full name|name|contact|employee|customer|patient|applicant|recipient|dear|attn)", r"[A-Z][a-z'’-]+(?: [A-Z][a-z'’-]+){0,2}", false, true),
    (CAT_DATE, r"(?:date|dated|effective|due|issued)", r"(?:\d{1,4}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{1,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})", false, false),
];

struct HpBundle {
    form_set: RegexSet,
    forms: Vec<FormRule>,
    cue_set: RegexSet,
    cues: Vec<CueRule>,
    full_cues: Vec<CueRule>,
    secret_colon_re: Regex,
}

const SEP_RE: &str = r"[ \t]*(?:(?:is|was|as|on|at|of)\b[ \t]*)?(?:[:=#|]\s*|->\s*|- \s*|[ \t]+)";

static HP_BUNDLE: Lazy<HpBundle> = Lazy::new(|| {
    let f_pats: Vec<&str> = HP_PATTERNS.iter().map(|p| p.1).collect();
    let form_set = RegexSet::new(&f_pats).expect("valid HP form RegexSet");
    let forms = HP_PATTERNS
        .iter()
        .map(|&(cat, pat, guard, strip_colon, luhn_card)| FormRule {
            cat,
            re: Regex::new(pat).expect("valid HP form regex"),
            guard,
            strip_colon,
            luhn_card,
        })
        .collect();

    let mut c_pats = Vec::with_capacity(HP_CUES_DEF.len());
    let mut cues = Vec::with_capacity(HP_CUES_DEF.len());
    for &(cat, cue, val, check_stop) in HP_CUES_DEF {
        let full = format!(r"(?i)(?P<key>{cue})\b{SEP_RE}(?P<value>{val})");
        c_pats.push(full.clone());
        cues.push(CueRule {
            cat,
            re: Regex::new(&full).expect("valid HP cue regex"),
            check_id_stop: check_stop,
        });
    }
    let mut full_cues = Vec::with_capacity(FULL_EXTRA_CUES_DEF.len());
    for &(cat, cue, val, check_stop, cs_val) in FULL_EXTRA_CUES_DEF {
        let val_expr = if cs_val {
            format!(r"(?-i:{val})")
        } else {
            val.to_owned()
        };
        let full = format!(r"(?i)(?P<key>{cue})\b{SEP_RE}(?P<value>{val_expr})");
        full_cues.push(CueRule {
            cat,
            re: Regex::new(&full).expect("valid full cue regex"),
            check_id_stop: check_stop,
        });
    }
    let cue_set = RegexSet::new(&c_pats).expect("valid HP cue RegexSet");
    let secret_colon_re =
        Regex::new(r"(?i)\bsecret[ \t]*[:=#|][ \t]*(?P<value>[^\n\r|;\t]{1,174})").unwrap();
    HpBundle {
        form_set,
        forms,
        cue_set,
        cues,
        full_cues,
        secret_colon_re,
    }
});

#[inline]
fn trim_right_strip(s: &str, a: usize, mut b: usize, strip_colon: bool) -> usize {
    while b > a {
        let last = s[..b].as_bytes()[b - 1];
        let do_strip = match last {
            b' ' | b',' | b'.' | b'?' | b'!' | b'\n' | b'\r' | b'\t' => true,
            b':' => !strip_colon,
            _ => false,
        };
        if do_strip {
            b -= 1;
        } else {
            break;
        }
    }
    b
}

#[inline]
fn is_id_stopword(val: &str) -> bool {
    let lower = val.to_ascii_lowercase();
    ID_STOP.contains(&lower.as_str())
}

const VERSION_PREFIXES: &[&str] = &[
    "version", "ver", "ver.", "release", "rel", "build", "sdk",
    "python", "rust", "node", "torch", "onnx", "v",
];

const SW_LICENSE_PREFIXES: &[&str] = &[
    "apache", "mit", "bsd", "gnu", "gpl", "lgpl", "mpl",
    "mozilla", "open", "software", "commons", "cc",
];

fn is_version_prefix(text: &str, start: usize) -> bool {
    let bytes = text.as_bytes();
    let mut i = start;
    while i > 0 && matches!(bytes[i - 1], b' ' | b'\t' | b':' | b'=' | b'#') {
        i -= 1;
    }
    let mut j = i;
    while j > 0 && (bytes[j - 1].is_ascii_alphanumeric() || matches!(bytes[j - 1], b'_' | b'.' | b'-')) {
        j -= 1;
    }
    let word = text[j..i].to_ascii_lowercase();
    if VERSION_PREFIXES.contains(&word.as_str()) {
        return true;
    }
    if let Some((_, tail)) = word.rsplit_once('-') {
        return VERSION_PREFIXES.contains(&tail);
    }
    false
}

fn is_ipv4_simple(val: &str) -> bool {
    let mut dots = 0usize;
    let mut seg_len = 0usize;
    for b in val.bytes() {
        if b == b'.' {
            if seg_len == 0 || seg_len > 3 {
                return false;
            }
            dots += 1;
            seg_len = 0;
        } else if b.is_ascii_digit() {
            seg_len += 1;
        } else {
            return false;
        }
    }
    dots == 3 && (1..=3).contains(&seg_len)
}

fn is_sw_version(val: &str) -> bool {
    let parts: Vec<&str> = val.trim().split('.').collect();
    if parts.len() != 2 && parts.len() != 3 {
        return false;
    }
    parts.iter().all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
}

fn is_software_license_cue(text: &str, key_start: usize, key_end: usize, val: &str) -> bool {
    let key = text[key_start..key_end].trim().to_ascii_lowercase();
    if !key.starts_with("licens") && !key.starts_with("licenc") {
        return false;
    }
    if is_sw_version(val) {
        return true;
    }
    let bytes = text.as_bytes();
    let mut i = key_start;
    while i > 0 && matches!(bytes[i - 1], b' ' | b'\t' | b'\n' | b'\r') {
        i -= 1;
    }
    let mut j = i;
    while j > 0 && (bytes[j - 1].is_ascii_alphanumeric() || matches!(bytes[j - 1], b'_' | b'-')) {
        j -= 1;
    }
    let prev = text[j..i].to_ascii_lowercase();
    if SW_LICENSE_PREFIXES.contains(&prev.as_str()) {
        return true;
    }
    text[..i].to_ascii_lowercase().ends_with("creative commons")
}

/// Scan `high_precision` forms and cues directly (individual Rust `Regex` literals use SIMD prefilters).
pub fn scan_high_precision_into(text: &str, out: &mut Vec<CompactFinding>) {
    out.clear();
    let bundle = &*HP_BUNDLE;
    for rule in &bundle.forms {
        for m in rule.re.find_iter(text) {
            let a = m.start();
            let b_raw = m.end();
            if !check_guard(text, a, b_raw, rule.guard) {
                continue;
            }
            let b = trim_right_strip(text, a, b_raw, rule.strip_colon);
            if b <= a {
                continue;
            }
            if rule.cat == CAT_NETWORK_ADDR && is_ipv4_simple(&text[a..b]) && is_version_prefix(text, a) {
                continue;
            }
            let mut conf = 0.98_f32;
            if rule.luhn_card {
                let mut digits = [0u8; 24];
                let mut n = 0usize;
                for &ch in text[a..b].as_bytes() {
                    if ch.is_ascii_digit() && n < digits.len() {
                        digits[n] = ch;
                        n += 1;
                    }
                }
                conf = if luhn(&digits[..n]) { 0.99 } else { 0.90 };
            }
            out.push(CompactFinding::new(
                a as u32,
                b as u32,
                rule.cat,
                conf,
                ORIGIN_FORM,
                role_of_id(rule.cat),
                0.0,
                0.0,
            ));
        }
    }

    for rule in &bundle.cues {
        for caps in rule.re.captures_iter(text) {
            let km = caps.name("key").unwrap();
            if prev_char(text, km.start()).is_some_and(|c| is_word_char(c) || c == '@') {
                continue;
            }
            if rule.cat == CAT_CREDIT_CARD && text[..km.start()].to_ascii_lowercase().ends_with("id ") {
                continue;
            }
            let vm = caps.name("value").unwrap();
            let a = vm.start();
            let b = trim_right_strip(text, a, vm.end(), false);
            if b <= a {
                continue;
            }
            if rule.check_id_stop && is_id_stopword(&text[a..b]) {
                continue;
            }
            if rule.cat == CAT_NATIONAL_ID && is_software_license_cue(text, km.start(), km.end(), &text[a..b]) {
                continue;
            }
            out.push(CompactFinding::new(
                a as u32,
                b as u32,
                rule.cat,
                0.96,
                ORIGIN_CONTEXT,
                role_of_id(rule.cat),
                0.0,
                0.0,
            ));
        }
    }

    if text.as_bytes().windows(6).any(|w| w.eq_ignore_ascii_case(b"secret")) {
        for caps in bundle.secret_colon_re.captures_iter(text) {
            let vm = caps.name("value").unwrap();
            let a = vm.start();
            let b = trim_right_strip(text, a, vm.end(), false);
            if b > a {
                out.push(CompactFinding::new(
                    a as u32,
                    b as u32,
                    CAT_CREDENTIAL,
                    0.96,
                    ORIGIN_CONTEXT,
                    role_of_id(CAT_CREDENTIAL),
                    0.0,
                    0.0,
                ));
            }
        }
    }
}

/// Scan `full` rule mode (`high_precision` plus extra postal/address/person/date cues).
pub fn scan_full_into(text: &str, out: &mut Vec<CompactFinding>) {
    scan_high_precision_into(text, out);
    let bundle = &*HP_BUNDLE;
    for rule in &bundle.full_cues {
        for caps in rule.re.captures_iter(text) {
            let km = caps.name("key").unwrap();
            if prev_char(text, km.start()).is_some_and(|c| is_word_char(c) || c == '@') {
                continue;
            }
            let vm = caps.name("value").unwrap();
            let a = vm.start();
            let b = trim_right_strip(text, a, vm.end(), false);
            if b <= a {
                continue;
            }
            if rule.check_id_stop && is_id_stopword(&text[a..b]) {
                continue;
            }
            out.push(CompactFinding::new(
                a as u32,
                b as u32,
                rule.cat,
                0.90,
                ORIGIN_CONTEXT,
                role_of_id(rule.cat),
                0.0,
                0.0,
            ));
        }
    }
}

/// Dispatch rule scanning by `RuleMode`.
pub fn scan_rules_into(text: &str, mode: RuleMode, out: &mut Vec<CompactFinding>) {
    match mode {
        RuleMode::HighPrecision => scan_high_precision_into(text, out),
        RuleMode::Full => scan_full_into(text, out),
    }
}

/// Legacy `RegexSet`-prefiltered scan (kept for Criterion A/B comparison; ~23x slower on short prose).
pub fn scan_high_precision_regexset(text: &str, out: &mut Vec<CompactFinding>) {
    out.clear();
    let bundle = &*HP_BUNDLE;
    for idx in bundle.form_set.matches(text).iter() {
        let rule = &bundle.forms[idx];
        for m in rule.re.find_iter(text) {
            let a = m.start();
            let b_raw = m.end();
            if !check_guard(text, a, b_raw, rule.guard) {
                continue;
            }
            let b = trim_right_strip(text, a, b_raw, rule.strip_colon);
            if b <= a {
                continue;
            }
            let mut conf = 0.98_f32;
            if rule.luhn_card {
                let mut digits = [0u8; 24];
                let mut n = 0usize;
                for &ch in text[a..b].as_bytes() {
                    if ch.is_ascii_digit() && n < digits.len() {
                        digits[n] = ch;
                        n += 1;
                    }
                }
                conf = if luhn(&digits[..n]) { 0.99 } else { 0.90 };
            }
            out.push(CompactFinding::new(
                a as u32,
                b as u32,
                rule.cat,
                conf,
                ORIGIN_FORM,
                role_of_id(rule.cat),
                0.0,
                0.0,
            ));
        }
    }

    for idx in bundle.cue_set.matches(text).iter() {
        let rule = &bundle.cues[idx];
        for caps in rule.re.captures_iter(text) {
            let km = caps.name("key").unwrap();
            if prev_char(text, km.start()).is_some_and(|c| is_word_char(c) || c == '@') {
                continue;
            }
            if rule.cat == CAT_CREDIT_CARD && text[..km.start()].to_ascii_lowercase().ends_with("id ") {
                continue;
            }
            let vm = caps.name("value").unwrap();
            let a = vm.start();
            let b = trim_right_strip(text, a, vm.end(), false);
            if b <= a {
                continue;
            }
            if rule.check_id_stop && is_id_stopword(&text[a..b]) {
                continue;
            }
            out.push(CompactFinding::new(
                a as u32,
                b as u32,
                rule.cat,
                0.96,
                ORIGIN_CONTEXT,
                role_of_id(rule.cat),
                0.0,
                0.0,
            ));
        }
    }

    if text.as_bytes().windows(6).any(|w| w.eq_ignore_ascii_case(b"secret")) {
        for caps in bundle.secret_colon_re.captures_iter(text) {
            let vm = caps.name("value").unwrap();
            let a = vm.start();
            let b = trim_right_strip(text, a, vm.end(), false);
            if b > a {
                out.push(CompactFinding::new(
                    a as u32,
                    b as u32,
                    CAT_CREDENTIAL,
                    0.96,
                    ORIGIN_CONTEXT,
                    role_of_id(CAT_CREDENTIAL),
                    0.0,
                    0.0,
                ));
            }
        }
    }
}

/// Scan `@`-containing tokens not already covered by findings -> `unknown_sensitive`.
pub fn scan_at_tokens_into(text: &str, existing: &[CompactFinding], out: &mut Vec<CompactFinding>) {
    for (ws_start, token) in text.split_whitespace().map(|tok| {
        let ptr = tok.as_ptr() as usize - text.as_ptr() as usize;
        (ptr, tok)
    }) {
        if !token.contains('@') {
            continue;
        }
        let mut a = ws_start;
        let mut b = ws_start + token.len();
        while a < b && matches!(text.as_bytes()[a], b'"' | b'\'' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'.' | b',' | b';' | b':' | b'!' | b'?' | b'`') {
            a += 1;
        }
        while b > a && matches!(text.as_bytes()[b - 1], b'"' | b'\'' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'.' | b',' | b';' | b':' | b'!' | b'?' | b'`') {
            b -= 1;
        }
        if b <= a {
            continue;
        }
        let slice = &text[a..b];
        if let Some(pos) = slice.find('@') {
            if pos == 0 || pos + 1 >= slice.len() {
                continue;
            }
        }
        let covered = existing.iter().any(|f| (f.start as usize) <= a && (f.end as usize) >= b);
        if !covered {
            out.push(CompactFinding::new(
                a as u32,
                b as u32,
                CAT_UNKNOWN,
                0.60,
                ORIGIN_UNCERTAIN,
                role_of_id(CAT_UNKNOWN),
                0.0,
                0.0,
            ));
        }
    }
}
