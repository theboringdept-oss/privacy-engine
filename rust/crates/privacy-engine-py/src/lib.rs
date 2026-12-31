//! Optional PyO3 accelerator module (`_privacy_engine_rs`) for `privacy-engine`.

use std::collections::HashMap;

use privacy_engine_core::decode::{decode_bio_into, interpret_into, CompactFinding};
use privacy_engine_core::features::{encode_into, FeatureScratch, WIDTH};
use privacy_engine_core::normalize::{ascii_check, NormalizeError};
use privacy_engine_core::regional::{scan_regions_into, Region};
use privacy_engine_core::rules::scan_high_precision_into;
use privacy_engine_core::taxonomy::{origin_name, CATEGORIES, ROLES};
use privacy_engine_core::vault::{SessionVault, StreamRestorer};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

type PyFindingTuple = (usize, usize, &'static str, f32, &'static str, &'static str, f32, f32);

fn finding_tuple(f: &CompactFinding) -> PyFindingTuple {
    (
        f.start as usize,
        f.end as usize,
        CATEGORIES[f.category as usize],
        f.confidence,
        origin_name(f.origin),
        ROLES[f.role as usize],
        f.risk,
        f.ambiguity,
    )
}

fn to_char_tuples(text: &str, raw: Vec<CompactFinding>) -> Vec<PyFindingTuple> {
    if text.is_ascii() {
        raw.iter().map(finding_tuple).collect()
    } else {
        raw.iter()
            .map(|f| {
                let ca = text[..f.start as usize].chars().count();
                let cb = ca + text[f.start as usize..f.end as usize].chars().count();
                let mut cf = *f;
                cf.start = ca as u32;
                cf.end = cb as u32;
                finding_tuple(&cf)
            })
            .collect()
    }
}

fn parse_f32_bytes(raw: &[u8]) -> PyResult<Vec<f32>> {
    if raw.len() % 4 != 0 {
        return Err(PyValueError::new_err("logits_bytes length must be a multiple of 4"));
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

#[pyfunction]
fn normalize_ascii_check(text: &str) -> PyResult<bool> {
    match ascii_check(text) {
        Ok(v) => Ok(v),
        Err(NormalizeError::Controls) => Err(PyValueError::new_err("controls")),
        Err(NormalizeError::UnsupportedText) => Err(PyValueError::new_err("unsupported_text")),
        Err(NormalizeError::UnsupportedNormalisation) => Err(PyValueError::new_err("unsupported_normalisation")),
    }
}

/// Encode `source-token-v1` features -> `(char_spans, flat_int64_matrix, n_tokens, width)`.
#[pyfunction]
fn encode_features(text: &str) -> (Vec<(usize, usize)>, Vec<i64>, usize, usize) {
    let mut scratch = FeatureScratch::with_capacity(text.len() / 4 + 8);
    encode_into(text, &mut scratch);
    let n = scratch.char_spans.len();
    (scratch.char_spans, scratch.matrix, n, WIDTH)
}

/// Encode `source-token-v1` features as raw native-endian `int64` bytes (no Python int boxing).
#[pyfunction]
fn encode_features_bytes<'py>(
    py: Python<'py>,
    text: &str,
) -> (Vec<(usize, usize)>, Bound<'py, PyBytes>, usize, usize) {
    let mut scratch = FeatureScratch::with_capacity(text.len() / 4 + 8);
    encode_into(text, &mut scratch);
    let n = scratch.char_spans.len();
    let mut buf = Vec::with_capacity(scratch.matrix.len() * 8);
    for v in &scratch.matrix {
        buf.extend_from_slice(&v.to_ne_bytes());
    }
    (scratch.char_spans, PyBytes::new(py, &buf), n, WIDTH)
}

/// Decode flat `onnx-17` logits `(n * 69)` into finding tuples.
#[pyfunction]
fn interpret_logits(
    logits: Vec<f32>,
    locs: Vec<(usize, usize)>,
    floor: f32,
    risk_cut: f32,
    temperature: f32,
) -> Vec<PyFindingTuple> {
    let mut out = Vec::new();
    interpret_into(&logits, &locs, floor, risk_cut, temperature, &mut out);
    out.iter().map(finding_tuple).collect()
}

/// Decode flat native-endian `float32` `onnx-17` logits bytes into finding tuples.
#[pyfunction]
fn interpret_logits_bytes(
    logits_bytes: &[u8],
    locs: Vec<(usize, usize)>,
    floor: f32,
    risk_cut: f32,
    temperature: f32,
) -> PyResult<Vec<PyFindingTuple>> {
    let logits = parse_f32_bytes(logits_bytes)?;
    let mut out = Vec::new();
    interpret_into(&logits, &locs, floor, risk_cut, temperature, &mut out);
    Ok(out.iter().map(finding_tuple).collect())
}

/// Decode flat BIO logits `(n * num_labels)` into finding tuples.
#[pyfunction]
fn decode_bio_logits(
    logits: Vec<f32>,
    offsets: Vec<(usize, usize)>,
    parsed_labels: Vec<(u8, u8)>,
    threshold: f32,
    temperature: f32,
) -> Vec<PyFindingTuple> {
    let mut out = Vec::new();
    decode_bio_into(&logits, &offsets, &parsed_labels, threshold, temperature, &mut out);
    out.iter().map(finding_tuple).collect()
}

/// Decode flat native-endian `float32` BIO logits bytes into finding tuples.
#[pyfunction]
fn decode_bio_logits_bytes(
    logits_bytes: &[u8],
    offsets: Vec<(usize, usize)>,
    parsed_labels: Vec<(u8, u8)>,
    threshold: f32,
    temperature: f32,
) -> PyResult<Vec<PyFindingTuple>> {
    let logits = parse_f32_bytes(logits_bytes)?;
    let mut out = Vec::new();
    decode_bio_into(&logits, &offsets, &parsed_labels, threshold, temperature, &mut out);
    Ok(out.iter().map(finding_tuple).collect())
}

/// Scan text with linear-time DFA `high_precision` rules, returning char-indexed finding tuples.
#[pyfunction]
fn scan_high_precision(text: &str) -> Vec<PyFindingTuple> {
    let mut raw = Vec::new();
    scan_high_precision_into(text, &mut raw);
    to_char_tuples(text, raw)
}

/// Scan text with opt-in regional identifier packs (`us`, `uk`, `eu`, `sg`).
#[pyfunction]
fn scan_regions(text: &str, regions: Vec<String>) -> Vec<PyFindingTuple> {
    let regs: Vec<Region> = regions.iter().filter_map(|s| Region::parse(s)).collect();
    let mut raw = Vec::new();
    scan_regions_into(text, &regs, &mut raw);
    to_char_tuples(text, raw)
}

/// Restore `[[pe:...]]` tokens in `text` using caller mapping while re-masking newly emitted PII.
#[pyfunction]
fn restore_with_vault(text: &str, mapping: HashMap<String, String>) -> String {
    let vault = SessionVault::from_token_map(mapping);
    vault.restore_text(text)
}

/// Chunk-safe streaming restoration across split `[[pe:...]]` boundaries while re-masking newly emitted PII.
#[pyfunction]
fn restore_stream_chunks(chunks: Vec<String>, mapping: HashMap<String, String>) -> Vec<String> {
    let vault = SessionVault::from_token_map(mapping);
    let mut r = StreamRestorer::new(&vault);
    let mut out: Vec<String> = chunks.iter().map(|c| r.feed(c)).collect();
    let tail = r.flush();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

#[pymodule]
fn _privacy_engine_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(normalize_ascii_check, m)?)?;
    m.add_function(wrap_pyfunction!(encode_features, m)?)?;
    m.add_function(wrap_pyfunction!(encode_features_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(interpret_logits, m)?)?;
    m.add_function(wrap_pyfunction!(interpret_logits_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bio_logits, m)?)?;
    m.add_function(wrap_pyfunction!(decode_bio_logits_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(scan_high_precision, m)?)?;
    m.add_function(wrap_pyfunction!(scan_regions, m)?)?;
    m.add_function(wrap_pyfunction!(restore_with_vault, m)?)?;
    m.add_function(wrap_pyfunction!(restore_stream_chunks, m)?)?;
    Ok(())
}
