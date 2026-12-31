//! Verified native ONNX detector loader (`onnx-17` and `onnx-transformer-v1`).
//!
//! Uses `ort` (`load-dynamic`) pointing at `libonnxruntime.so` and Rust `tokenizers`.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use rayon::prelude::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::decode::{decode_bio_into, interpret_into, select_windows, CompactFinding, TOTAL_HEADS};
use crate::engine::{protect_with_findings, protect_with_options as engine_protect_with_options, ProtectOptions, ProtectResult};
use crate::features::{encode_into, windows, FeatureScratch, LIMIT, STRIDE, WIDTH};
use crate::normalize::normalize;
use crate::regional::Region;
use crate::rules::RuleMode;
use crate::taxonomy::{category_id, CATEGORIES};
use crate::vault::{PolicyPreset, SessionVault};

#[derive(Debug, Deserialize)]
struct NanoDecoder {
    floor: f32,
    risk_cut: f32,
    temperature: f32,
}

#[derive(Debug, Deserialize)]
struct TransformerDecoder {
    threshold: f32,
    temperature: f32,
}

#[derive(Debug, Deserialize)]
struct RawManifest {
    name: Option<String>,
    format: String,
    sha256: String,
    tokenizer_sha256: Option<String>,
    features: Option<String>,
    input_width: Option<usize>,
    categories: Option<Vec<String>>,
    labels: Option<Vec<String>>,
    max_length: Option<usize>,
    stride: Option<usize>,
    has_token_type_ids: Option<bool>,
    cls_id: Option<u32>,
    sep_id: Option<u32>,
    pad_id: Option<u32>,
    decoder: serde_json::Value,
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    format!("{:x}", hasher.finalize())
}

fn read_non_symlink(dir: &Path, file: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let p = dir.join(file);
    let meta = fs::symlink_metadata(&p).map_err(|e| format!("stat {file}: {e}"))?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return Err(format!("missing or symlinked {file}"));
    }
    if meta.len() as usize == 0 || meta.len() as usize > max_bytes {
        return Err(format!("file size out of bounds: {file}"));
    }
    fs::read(&p).map_err(|e| format!("read {file}: {e}"))
}

fn acquire_session<'a>(sessions: &'a [Mutex<Session>]) -> Result<MutexGuard<'a, Session>, String> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    if sessions.is_empty() {
        return Err("empty session pool".into());
    }
    if sessions.len() == 1 {
        return sessions[0].lock().map_err(|_| "session poisoned".to_string());
    }
    let start = NEXT.fetch_add(1, Ordering::Relaxed) % sessions.len();
    for offset in 0..sessions.len() {
        let idx = (start + offset) % sessions.len();
        if let Ok(guard) = sessions[idx].try_lock() {
            return Ok(guard);
        }
    }
    sessions[start].lock().map_err(|_| "session poisoned".to_string())
}

pub enum NativeModel {
    Nano {
        name: String,
        sessions: Vec<Mutex<Session>>,
        floor: f32,
        risk_cut: f32,
        temperature: f32,
    },
    Transformer {
        name: String,
        sessions: Vec<Mutex<Session>>,
        tokenizer: tokenizers::Tokenizer,
        parsed_labels: Vec<(u8, u8)>, // (0=O, 1=B, 2=I; cat_id)
        max_length: usize,
        stride: usize,
        threshold: f32,
        temperature: f32,
        has_token_type_ids: bool,
        cls_id: Option<u32>,
        sep_id: Option<u32>,
        pad_id: i64,
    },
}

fn ort_env() -> Result<ort::environment::Environment, String> {
    static ENV: Mutex<Option<ort::environment::Environment>> = Mutex::new(None);
    let mut guard = ENV.lock().map_err(|_| "ort env poisoned".to_string())?;
    if let Some(env) = guard.as_ref() {
        return Ok(env.clone());
    }
    let builder = match std::env::var("ORT_DYLIB_PATH") {
        Ok(path) if !path.is_empty() => {
            ort::init_from(&path).map_err(|e| format!("ort load dylib {path}: {e}"))?
        }
        _ => ort::init(),
    };
    let env = builder
        .with_name("privacy-engine")
        .build()
        .map_err(|e| format!("ort env init: {e}"))?;
    *guard = Some(env.clone());
    Ok(env)
}

fn trim_bio_findings(text: &str, findings: &mut Vec<CompactFinding>) {
    findings.retain_mut(|f| {
        let mut a = f.start as usize;
        let mut b = f.end as usize;
        if a > text.len()
            || b > text.len()
            || a >= b
            || !text.is_char_boundary(a)
            || !text.is_char_boundary(b)
        {
            return false;
        }
        while a < b {
            let ch = text[a..].chars().next().unwrap();
            if ch.is_whitespace() {
                a += ch.len_utf8();
            } else {
                break;
            }
        }
        while b > a {
            let ch = text[..b].chars().next_back().unwrap();
            if ch.is_whitespace() {
                b -= ch.len_utf8();
            } else {
                break;
            }
        }
        f.start = a as u32;
        f.end = b as u32;
        b > a
    });
}

impl NativeModel {
    pub fn name(&self) -> &str {
        match self {
            NativeModel::Nano { name, .. } | NativeModel::Transformer { name, .. } => name,
        }
    }

    pub fn load(dir: &Path, threads: usize) -> Result<Self, String> {
        Self::load_with_pool(dir, threads, 1)
    }

    pub fn load_with_pool(dir: &Path, threads: usize, pool_size: usize) -> Result<Self, String> {
        let pool_size = pool_size.max(1);
        let raw_manifest = read_non_symlink(dir, "model.json", 64_000)?;
        let meta: RawManifest =
            serde_json::from_slice(&raw_manifest).map_err(|e| format!("parse model.json: {e}"))?;
        let name = meta.name.unwrap_or_else(|| meta.format.clone());
        let onnx_bytes = read_non_symlink(dir, "detector.onnx", 512 * 1024 * 1024)?;
        if sha256_hex(&onnx_bytes) != meta.sha256 {
            return Err("detector.onnx sha256 mismatch".into());
        }

        let env = ort_env()?;
        let mut sessions = Vec::with_capacity(pool_size);
        for _ in 0..pool_size {
            let session = Session::builder(&env)
                .map_err(|e| format!("ort builder: {e}"))?
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| format!("ort opt: {e}"))?
                .with_intra_threads(threads)
                .map_err(|e| format!("ort intra: {e}"))?
                .with_inter_threads(1)
                .map_err(|e| format!("ort inter: {e}"))?
                .commit_from_memory(&onnx_bytes)
                .map_err(|e| format!("ort load: {e}"))?;
            sessions.push(Mutex::new(session));
        }

        match meta.format.as_str() {
            "onnx-17" => {
                if meta.features.as_deref() != Some("source-token-v1")
                    || meta.input_width != Some(WIDTH)
                {
                    return Err("incompatible onnx-17 manifest".into());
                }
                if let Some(cats) = &meta.categories {
                    if cats.len() != CATEGORIES.len()
                        || cats.iter().zip(CATEGORIES.iter()).any(|(a, b)| a != b)
                    {
                        return Err("categories mismatch".into());
                    }
                }
                let dec: NanoDecoder = serde_json::from_value(meta.decoder)
                    .map_err(|e| format!("nano decoder: {e}"))?;
                Ok(NativeModel::Nano {
                    name,
                    sessions,
                    floor: dec.floor,
                    risk_cut: dec.risk_cut,
                    temperature: dec.temperature,
                })
            }
            "onnx-transformer-v1" => {
                let tok_sha = meta
                    .tokenizer_sha256
                    .ok_or_else(|| "missing tokenizer_sha256".to_string())?;
                let tok_bytes = read_non_symlink(dir, "tokenizer.json", 16 * 1024 * 1024)?;
                if sha256_hex(&tok_bytes) != tok_sha {
                    return Err("tokenizer.json sha256 mismatch".into());
                }
                let mut tokenizer = tokenizers::Tokenizer::from_bytes(&tok_bytes)
                    .map_err(|e| format!("load tokenizer: {e}"))?;
                let _ = tokenizer.with_truncation(None);
                tokenizer.with_padding(None);

                let labels = meta.labels.ok_or_else(|| "missing labels".to_string())?;
                let mut parsed_labels = Vec::with_capacity(labels.len());
                for lbl in labels {
                    if lbl == "O" {
                        parsed_labels.push((0u8, 0u8));
                    } else if let Some(rest) = lbl.strip_prefix("B-") {
                        let cid = category_id(rest)
                            .ok_or_else(|| format!("unknown label category: {rest}"))?;
                        parsed_labels.push((1u8, cid));
                    } else if let Some(rest) = lbl.strip_prefix("I-") {
                        let cid = category_id(rest)
                            .ok_or_else(|| format!("unknown label category: {rest}"))?;
                        parsed_labels.push((2u8, cid));
                    } else {
                        return Err(format!("invalid label: {lbl}"));
                    }
                }
                let dec: TransformerDecoder = serde_json::from_value(meta.decoder)
                    .map_err(|e| format!("transformer decoder: {e}"))?;
                let cls_id = meta
                    .cls_id
                    .or_else(|| tokenizer.token_to_id("[CLS]"))
                    .or_else(|| tokenizer.token_to_id("<s>"));
                let sep_id = meta
                    .sep_id
                    .or_else(|| tokenizer.token_to_id("[SEP]"))
                    .or_else(|| tokenizer.token_to_id("</s>"));
                let pad_id = meta
                    .pad_id
                    .or_else(|| tokenizer.token_to_id("[PAD]"))
                    .or_else(|| tokenizer.token_to_id("<pad>"))
                    .unwrap_or(0) as i64;
                Ok(NativeModel::Transformer {
                    name,
                    sessions,
                    tokenizer,
                    parsed_labels,
                    max_length: meta.max_length.ok_or_else(|| "missing max_length".to_string())?,
                    stride: meta.stride.ok_or_else(|| "missing stride".to_string())?,
                    threshold: dec.threshold,
                    temperature: dec.temperature,
                    has_token_type_ids: meta.has_token_type_ids.unwrap_or(false),
                    cls_id,
                    sep_id,
                    pad_id,
                })
            }
            other => Err(format!("unsupported format: {other}")),
        }
    }

    pub fn detect(&self, text: &str, scratch: &mut FeatureScratch) -> Result<Vec<CompactFinding>, String> {
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let mut findings = Vec::new();
        match self {
            NativeModel::Nano {
                sessions,
                floor,
                risk_cut,
                temperature,
                ..
            } => {
                encode_into(text, scratch);
                let n = scratch.byte_spans.len();
                if n == 0 {
                    return Ok(Vec::new());
                }
                let wins = windows(n, LIMIT, STRIDE);
                let mut owned_outs: Vec<Vec<f32>> = Vec::with_capacity(wins.len());
                {
                    let mut sess = acquire_session(sessions)?;
                    for &(i, j) in &wins {
                        let len = j - i;
                        let slice = &scratch.matrix[i * WIDTH..j * WIDTH];
                        let input = TensorRef::from_array_view(([1usize, len, WIDTH], slice))
                            .map_err(|e| e.to_string())?;
                        let outputs = sess
                            .run(ort::inputs!["tokens" => input])
                            .map_err(|e| format!("ort run: {e}"))?;
                        let (_, raw) = outputs["scores"]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| format!("extract scores: {e}"))?;
                        owned_outs.push(raw.to_vec());
                    }
                }
                let refs: Vec<&[f32]> = owned_outs.iter().map(|v| v.as_slice()).collect();
                let logits = if wins.len() > 1 {
                    select_windows(&wins, &refs, n, TOTAL_HEADS)
                } else {
                    owned_outs.remove(0)
                };
                interpret_into(&logits, &scratch.byte_spans, *floor, *risk_cut, *temperature, &mut findings);
            }
            NativeModel::Transformer {
                sessions,
                tokenizer,
                parsed_labels,
                max_length,
                stride,
                threshold,
                temperature,
                has_token_type_ids,
                cls_id,
                sep_id,
                ..
            } => {
                let enc = tokenizer
                    .encode(text, false)
                    .map_err(|e| format!("tokenize: {e}"))?;
                let ids = enc.get_ids();
                let offsets = enc.get_offsets();
                let n = ids.len();
                if n == 0 {
                    return Ok(Vec::new());
                }
                let has_special = cls_id.is_some() && sep_id.is_some();
                let inner_max = max_length - if has_special { 2 } else { 0 };
                let wins = windows(n, inner_max, (*stride).min(inner_max));
                let num_labels = parsed_labels.len();
                let mut win_outs: Vec<Vec<f32>> = Vec::with_capacity(wins.len());
                let mut seq_buf: Vec<i64> = Vec::with_capacity(*max_length);
                let mut mask_buf: Vec<i64> = Vec::with_capacity(*max_length);
                let mut tti_buf: Vec<i64> = Vec::with_capacity(if *has_token_type_ids { *max_length } else { 0 });
                {
                    let mut sess = acquire_session(sessions)?;
                    for &(i, j) in &wins {
                        seq_buf.clear();
                        if let (Some(c), Some(s)) = (cls_id, sep_id) {
                            seq_buf.push(*c as i64);
                            seq_buf.extend(ids[i..j].iter().map(|&x| x as i64));
                            seq_buf.push(*s as i64);
                        } else {
                            seq_buf.extend(ids[i..j].iter().map(|&x| x as i64));
                        }
                        let seq_len = seq_buf.len();
                        mask_buf.clear();
                        mask_buf.resize(seq_len, 1_i64);
                        let t_ids = TensorRef::from_array_view(([1usize, seq_len], seq_buf.as_slice()))
                            .map_err(|e| e.to_string())?;
                        let t_mask = TensorRef::from_array_view(([1usize, seq_len], mask_buf.as_slice()))
                            .map_err(|e| e.to_string())?;
                        let outputs = if *has_token_type_ids {
                            tti_buf.clear();
                            tti_buf.resize(seq_len, 0_i64);
                            let t_tti = TensorRef::from_array_view(([1usize, seq_len], tti_buf.as_slice()))
                                .map_err(|e| e.to_string())?;
                            sess.run(ort::inputs![
                                "input_ids" => t_ids,
                                "attention_mask" => t_mask,
                                "token_type_ids" => t_tti
                            ])
                        } else {
                            sess.run(ort::inputs![
                                "input_ids" => t_ids,
                                "attention_mask" => t_mask
                            ])
                        }
                        .map_err(|e| format!("ort transformer run: {e}"))?;
                        let (_, raw) = outputs["logits"]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| format!("extract logits: {e}"))?;
                        let inner_raw = if has_special {
                            &raw[num_labels..raw.len() - num_labels]
                        } else {
                            raw
                        };
                        win_outs.push(inner_raw.to_vec());
                    }
                }
                let refs: Vec<&[f32]> = win_outs.iter().map(|v| v.as_slice()).collect();
                let logits = if wins.len() > 1 {
                    select_windows(&wins, &refs, n, num_labels)
                } else {
                    win_outs.remove(0)
                };
                decode_bio_into(&logits, offsets, parsed_labels, *threshold, *temperature, &mut findings);
                trim_bio_findings(text, &mut findings);
            }
        }
        Ok(findings)
    }

    /// Detect findings across a batch of texts.
    ///
    /// - `Nano`: runs exact unpadded inference in parallel via `rayon` across the session pool.
    /// - `Transformer`: length-sorts windows into padded micro-batches (batch size <= 8) with `attention_mask=0` on pads.
    pub fn detect_batch(&self, texts: &[&str]) -> Result<Vec<Vec<CompactFinding>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            NativeModel::Nano { .. } => texts
                .par_iter()
                .map_init(
                    || FeatureScratch::with_capacity(256),
                    |sc, t| self.detect(t, sc),
                )
                .collect(),
            NativeModel::Transformer {
                sessions,
                tokenizer,
                parsed_labels,
                max_length,
                stride,
                threshold,
                temperature,
                has_token_type_ids,
                cls_id,
                sep_id,
                pad_id,
                ..
            } => {
                let has_special = cls_id.is_some() && sep_id.is_some();
                let inner_max = max_length - if has_special { 2 } else { 0 };
                let num_labels = parsed_labels.len();

                struct DocMeta {
                    offsets: Vec<(usize, usize)>,
                    wins: Vec<(usize, usize)>,
                    win_outs: Vec<Vec<f32>>,
                    n_toks: usize,
                }
                let mut doc_metas: Vec<Option<DocMeta>> = Vec::with_capacity(texts.len());
                let mut all_wins: Vec<(usize, usize, Vec<i64>)> = Vec::new();

                for (di, &t) in texts.iter().enumerate() {
                    if t.trim().is_empty() {
                        doc_metas.push(None);
                        continue;
                    }
                    let enc = tokenizer.encode(t, false).map_err(|e| format!("tokenize: {e}"))?;
                    let ids = enc.get_ids();
                    if ids.is_empty() {
                        doc_metas.push(None);
                        continue;
                    }
                    let wins = windows(ids.len(), inner_max, (*stride).min(inner_max));
                    let mut win_outs = Vec::with_capacity(wins.len());
                    for (wi, &(i, j)) in wins.iter().enumerate() {
                        let mut seq = Vec::with_capacity((j - i) + 2);
                        if let (Some(c), Some(s)) = (cls_id, sep_id) {
                            seq.push(*c as i64);
                            seq.extend(ids[i..j].iter().map(|&x| x as i64));
                            seq.push(*s as i64);
                        } else {
                            seq.extend(ids[i..j].iter().map(|&x| x as i64));
                        }
                        all_wins.push((di, wi, seq));
                        win_outs.push(Vec::new());
                    }
                    doc_metas.push(Some(DocMeta {
                        offsets: enc.get_offsets().to_vec(),
                        wins,
                        win_outs,
                        n_toks: ids.len(),
                    }));
                }

                // Length-sort windows to minimize padding inside micro-batches of up to 8.
                all_wins.sort_by_key(|(_, _, seq)| seq.len());
                const MICRO_BATCH: usize = 8;
                let mut batch_ids: Vec<i64> = Vec::new();
                let mut batch_mask: Vec<i64> = Vec::new();
                let mut batch_tti: Vec<i64> = Vec::new();
                {
                    let mut sess = acquire_session(sessions)?;
                    for chunk in all_wins.chunks(MICRO_BATCH) {
                        let bsz = chunk.len();
                        let max_seq = chunk.iter().map(|(_, _, s)| s.len()).max().unwrap_or(0);
                        batch_ids.clear();
                        batch_ids.resize(bsz * max_seq, *pad_id);
                        batch_mask.clear();
                        batch_mask.resize(bsz * max_seq, 0_i64);
                        for (bi, (_, _, seq)) in chunk.iter().enumerate() {
                            let base = bi * max_seq;
                            batch_ids[base..base + seq.len()].copy_from_slice(seq);
                            batch_mask[base..base + seq.len()].fill(1_i64);
                        }
                        let t_ids = TensorRef::from_array_view(([bsz, max_seq], batch_ids.as_slice()))
                            .map_err(|e| e.to_string())?;
                        let t_mask = TensorRef::from_array_view(([bsz, max_seq], batch_mask.as_slice()))
                            .map_err(|e| e.to_string())?;
                        let outputs = if *has_token_type_ids {
                            batch_tti.clear();
                            batch_tti.resize(bsz * max_seq, 0_i64);
                            let t_tti = TensorRef::from_array_view(([bsz, max_seq], batch_tti.as_slice()))
                                .map_err(|e| e.to_string())?;
                            sess.run(ort::inputs![
                                "input_ids" => t_ids,
                                "attention_mask" => t_mask,
                                "token_type_ids" => t_tti
                            ])
                        } else {
                            sess.run(ort::inputs![
                                "input_ids" => t_ids,
                                "attention_mask" => t_mask
                            ])
                        }
                        .map_err(|e| format!("ort transformer batch run: {e}"))?;
                        let (_, raw) = outputs["logits"]
                            .try_extract_tensor::<f32>()
                            .map_err(|e| format!("extract batch logits: {e}"))?;
                        let row_stride = max_seq * num_labels;
                        for (bi, &(di, wi, ref seq)) in chunk.iter().enumerate() {
                            let row = &raw[bi * row_stride..(bi + 1) * row_stride];
                            let valid_len = seq.len();
                            let inner = if has_special {
                                &row[num_labels..(valid_len - 1) * num_labels]
                            } else {
                                &row[..valid_len * num_labels]
                            };
                            if let Some(dm) = doc_metas[di].as_mut() {
                                dm.win_outs[wi] = inner.to_vec();
                            }
                        }
                    }
                }

                let mut results = Vec::with_capacity(texts.len());
                for (di, dm_opt) in doc_metas.into_iter().enumerate() {
                    let Some(mut dm) = dm_opt else {
                        results.push(Vec::new());
                        continue;
                    };
                    let refs: Vec<&[f32]> = dm.win_outs.iter().map(|v| v.as_slice()).collect();
                    let logits = if dm.wins.len() > 1 {
                        select_windows(&dm.wins, &refs, dm.n_toks, num_labels)
                    } else {
                        dm.win_outs.remove(0)
                    };
                    let mut findings = Vec::new();
                    decode_bio_into(&logits, &dm.offsets, parsed_labels, *threshold, *temperature, &mut findings);
                    trim_bio_findings(texts[di], &mut findings);
                    results.push(findings);
                }
                Ok(results)
            }
        }
    }

    pub fn protect_with_options(
        &self,
        text: &str,
        preset: PolicyPreset,
        rule_mode: RuleMode,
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
        let neural = self.detect(norm.as_str(), scratch)?;
        Ok(engine_protect_with_options(
            text,
            ProtectOptions {
                preset,
                rule_mode,
                regions,
                neural_findings: &neural,
            },
            vault,
        ))
    }

    pub fn protect(&self, text: &str, scratch: &mut FeatureScratch) -> Result<ProtectResult, String> {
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
        let neural = self.detect(norm.as_str(), scratch)?;
        Ok(protect_with_findings(text, &neural))
    }
}
