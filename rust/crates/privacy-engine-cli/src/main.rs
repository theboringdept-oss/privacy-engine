//! Standalone native Rust CLI & benchmark runner (`privacy-engine-rs`).

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::time::Instant;

use privacy_engine_core::cascade::CascadeModel;
use privacy_engine_core::engine::{protect_with_options, ProtectOptions, ProtectResult};
use privacy_engine_core::features::FeatureScratch;
use privacy_engine_core::onnx::NativeModel;
use privacy_engine_core::regional::Region;
use privacy_engine_core::rules::RuleMode;
use privacy_engine_core::taxonomy::{category_id, is_critical};
use privacy_engine_core::vault::{PolicyPreset, SessionVault};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct PanelSpan {
    start: usize,
    end: usize,
    #[serde(default)]
    value: String,
    label: String,
}

#[derive(Deserialize)]
struct PanelDoc {
    text: String,
    #[serde(default)]
    spans: Vec<PanelSpan>,
}

#[derive(Serialize)]
struct PanelMetrics {
    docs: usize,
    withheld: usize,
    withhold_rate: f64,
    total_spans: usize,
    span_coverage_all: f64,
    span_coverage_released: f64,
    critical_total: usize,
    critical_coverage_all: Option<f64>,
    person_total: usize,
    person_coverage_released: Option<f64>,
    clean_unchanged_rate: Option<f64>,
    fp_char_rate: f64,
    cpu_p50_ms: f64,
    cpu_p95_ms: f64,
    batch_docs_per_sec: f64,
    peak_rss_mb: f64,
    load_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    escalation_rate: Option<f64>,
}

enum Runner {
    Rules,
    Single(NativeModel),
    Cascade(CascadeModel),
}

impl Runner {
    fn protect_doc(
        &self,
        text: &str,
        preset: PolicyPreset,
        rule_mode: RuleMode,
        regions: &[Region],
        sc: &mut FeatureScratch,
        vault: Option<&mut SessionVault>,
    ) -> Result<ProtectResult, String> {
        match self {
            Runner::Rules => Ok(protect_with_options(
                text,
                ProtectOptions {
                    preset,
                    rule_mode,
                    regions,
                    neural_findings: &[],
                },
                vault,
            )),
            Runner::Single(m) => m.protect_with_options(text, preset, rule_mode, regions, sc, vault),
            Runner::Cascade(c) => c.protect(text, preset, regions, sc, vault),
        }
    }

    fn escalation_rate(&self) -> Option<f64> {
        match self {
            Runner::Cascade(c) => Some(round4(c.escalation_rate())),
            _ => None,
        }
    }
}

fn peak_rss_mb() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return (kb / 1024.0 * 10.0).round() / 10.0;
                    }
                }
            }
        }
    }
    0.0
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = String::from("rules");
    let mut model_dir: Option<PathBuf> = None;
    let mut nano_dir: Option<PathBuf> = None;
    let mut tf_dir: Option<PathBuf> = None;
    let mut conf_cut: f32 = 0.78;
    let mut risk_cut: f32 = 0.80;
    let mut cap_run: usize = 3;
    let mut merge_mode = privacy_engine_core::cascade::CascadeMerge::Replace;
    let mut preset = PolicyPreset::Llm;
    let mut rule_mode = RuleMode::HighPrecision;
    let mut regions: Vec<Region> = Vec::new();
    let mut threads: usize = 1;
    let mut sessions: usize = 1;
    let mut bench_panel: Option<PathBuf> = None;
    let mut batch_threads: usize = 4;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                model_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--nano" if i + 1 < args.len() => {
                nano_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--transformer" if i + 1 < args.len() => {
                tf_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--conf-cut" if i + 1 < args.len() => {
                conf_cut = args[i + 1].parse().unwrap_or(0.78);
                i += 2;
            }
            "--risk-cut" if i + 1 < args.len() => {
                risk_cut = args[i + 1].parse().unwrap_or(0.80);
                i += 2;
            }
            "--cap-run" if i + 1 < args.len() => {
                cap_run = args[i + 1].parse().unwrap_or(3);
                i += 2;
            }
            "--merge-mode" if i + 1 < args.len() => {
                merge_mode = privacy_engine_core::cascade::CascadeMerge::parse(&args[i + 1]);
                i += 2;
            }
            "--preset" if i + 1 < args.len() => {
                preset = PolicyPreset::parse(&args[i + 1]);
                i += 2;
            }
            "--rule-mode" if i + 1 < args.len() => {
                rule_mode = RuleMode::parse(&args[i + 1]);
                i += 2;
            }
            "--regions" if i + 1 < args.len() => {
                regions = args[i + 1]
                    .split(',')
                    .filter_map(Region::parse)
                    .collect();
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().unwrap_or(1).max(1);
                i += 2;
            }
            "--sessions" if i + 1 < args.len() => {
                sessions = args[i + 1].parse().unwrap_or(1).max(1);
                i += 2;
            }
            "--batch-threads" if i + 1 < args.len() => {
                batch_threads = args[i + 1].parse().unwrap_or(4).max(1);
                i += 2;
            }
            "--bench-panel" if i + 1 < args.len() => {
                bench_panel = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }

    let t_load = Instant::now();
    let runner = match mode.as_str() {
        "onnx" => {
            let dir = model_dir.unwrap_or_else(|| {
                eprintln!("--model <dir> required for --mode onnx");
                std::process::exit(2);
            });
            match NativeModel::load_with_pool(&dir, threads, sessions) {
                Ok(m) => {
                    let mut sc = FeatureScratch::with_capacity(160);
                    let _ = m.protect("Hello Alice Tan, email alice@example.invalid.", &mut sc);
                    Runner::Single(m)
                }
                Err(e) => {
                    eprintln!("ModelUnavailable: {e}");
                    std::process::exit(1);
                }
            }
        }
        "cascade" => {
            let nd = nano_dir.unwrap_or_else(|| {
                eprintln!("--nano <dir> required for --mode cascade");
                std::process::exit(2);
            });
            let td = tf_dir.unwrap_or_else(|| {
                eprintln!("--transformer <dir> required for --mode cascade");
                std::process::exit(2);
            });
            let nano = NativeModel::load_with_pool(&nd, threads, sessions).unwrap_or_else(|e| {
                eprintln!("ModelUnavailable (nano): {e}");
                std::process::exit(1);
            });
            let tf = NativeModel::load_with_pool(&td, threads, sessions).unwrap_or_else(|e| {
                eprintln!("ModelUnavailable (transformer): {e}");
                std::process::exit(1);
            });
            let mut sc = FeatureScratch::with_capacity(160);
            let _ = nano.protect("Hello Alice Tan, email alice@example.invalid.", &mut sc);
            let _ = tf.protect("Hello Alice Tan, email alice@example.invalid.", &mut sc);
            Runner::Cascade(
                CascadeModel::new(nano, tf, conf_cut, risk_cut)
                    .with_merge_mode(merge_mode)
                    .with_cap_run(cap_run),
            )
        }
        "rules" => {
            let mut sc = FeatureScratch::with_capacity(16);
            let _ = Runner::Rules.protect_doc(
                "Hello Alice Tan, email alice@example.invalid.",
                preset,
                rule_mode,
                &regions,
                &mut sc,
                None,
            );
            Runner::Rules
        }
        other => {
            eprintln!("Unsupported --mode {other}");
            std::process::exit(2);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    if let Some(panel_path) = bench_panel {
        let raw = fs::read_to_string(&panel_path).expect("read panel");
        let docs: Vec<PanelDoc> = raw
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("parse panel doc"))
            .collect();

        let mut scratch = FeatureScratch::with_capacity(256);
        let mut times_ms = Vec::with_capacity(docs.len());
        let mut withheld = 0usize;
        let mut total_spans = 0usize;
        let mut covered_all = 0usize;
        let mut covered_rel = 0usize;
        let mut rel_spans = 0usize;
        let mut crit_total = 0usize;
        let mut crit_cov = 0usize;
        let mut person_total = 0usize;
        let mut person_rel_total = 0usize;
        let mut person_rel_cov = 0usize;
        let mut clean_unchanged = 0usize;
        let mut total_chars = 0usize;
        let mut total_gold_chars = 0usize;
        let mut fp_chars = 0usize;

        for doc in &docs {
            let n_chars = doc.text.chars().count();
            total_chars += n_chars;
            let mut gold_mask = vec![false; n_chars];
            for sp in &doc.spans {
                let s0 = sp.start.min(n_chars);
                let s1 = sp.end.min(n_chars);
                total_gold_chars += s1.saturating_sub(s0);
                for flag in &mut gold_mask[s0..s1] {
                    *flag = true;
                }
            }

            let t0 = Instant::now();
            let res: ProtectResult = runner
                .protect_doc(&doc.text, preset, rule_mode, &regions, &mut scratch, None)
                .expect("protect");
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);

            if !res.allowed {
                withheld += 1;
                total_spans += doc.spans.len();
                covered_all += doc.spans.len();
                for sp in &doc.spans {
                    if let Some(cid) = category_id(&sp.label) {
                        if is_critical(cid) {
                            crit_total += 1;
                            crit_cov += 1;
                        }
                        if sp.label == "person" {
                            person_total += 1;
                        }
                    }
                }
                continue;
            }
            if doc.spans.is_empty() && res.output == doc.text {
                clean_unchanged += 1;
            }
            for sp in &doc.spans {
                total_spans += 1;
                rel_spans += 1;
                let val = if !sp.value.is_empty() {
                    sp.value.as_str()
                } else {
                    ""
                };
                let is_cov = val.chars().count() < 2 || !res.output.contains(val);
                if is_cov {
                    covered_all += 1;
                    covered_rel += 1;
                }
                if let Some(cid) = category_id(&sp.label) {
                    if is_critical(cid) {
                        crit_total += 1;
                        if is_cov {
                            crit_cov += 1;
                        }
                    }
                }
                if sp.label == "person" {
                    person_total += 1;
                    person_rel_total += 1;
                    if is_cov {
                        person_rel_cov += 1;
                    }
                }
            }
            for &(ba, bb) in &res.masked_ranges {
                let ca = doc.text[..ba].chars().count();
                let cb = ca + doc.text[ba..bb].chars().count();
                for k in ca..cb.min(n_chars) {
                    if !gold_mask[k] {
                        fp_chars += 1;
                    }
                }
            }
        }

        let escalation_rate = runner.escalation_rate();

        // Parallel rayon throughput pass
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(batch_threads)
            .build()
            .expect("rayon pool");
        let tb = Instant::now();
        pool.install(|| {
            docs.par_iter().for_each_init(
                || FeatureScratch::with_capacity(256),
                |sc, doc| {
                    let _ = runner
                        .protect_doc(&doc.text, preset, rule_mode, &regions, sc, None)
                        .expect("batch protect");
                },
            );
        });
        let batch_sec = tb.elapsed().as_secs_f64().max(1e-9);

        times_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = times_ms[times_ms.len() / 2];
        let p95 = times_ms[(((times_ms.len() as f64) * 0.95) as usize).min(times_ms.len() - 1)];
        let unmarked = (total_chars.saturating_sub(total_gold_chars)).max(1);

        let metrics = PanelMetrics {
            docs: docs.len(),
            withheld,
            withhold_rate: round4(withheld as f64 / docs.len().max(1) as f64),
            total_spans,
            span_coverage_all: round4(covered_all as f64 / total_spans.max(1) as f64),
            span_coverage_released: round4(covered_rel as f64 / rel_spans.max(1) as f64),
            critical_total: crit_total,
            critical_coverage_all: (crit_total > 0).then(|| round4(crit_cov as f64 / crit_total as f64)),
            person_total,
            person_coverage_released: (person_rel_total > 0)
                .then(|| round4(person_rel_cov as f64 / person_rel_total as f64)),
            clean_unchanged_rate: (total_spans == 0)
                .then(|| round4(clean_unchanged as f64 / docs.len().max(1) as f64)),
            fp_char_rate: round4(fp_chars as f64 / unmarked as f64),
            cpu_p50_ms: round3(p50),
            cpu_p95_ms: round3(p95),
            batch_docs_per_sec: (docs.len() as f64 / batch_sec * 10.0).round() / 10.0,
            peak_rss_mb: peak_rss_mb(),
            load_ms: (load_ms * 10.0).round() / 10.0,
            escalation_rate,
        };
        println!("{}", serde_json::to_string_pretty(&metrics).unwrap());
        return;
    }

    // One-shot stdin mode
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).expect("read stdin");
    let mut sc = FeatureScratch::with_capacity(256);
    let res = runner
        .protect_doc(&input, preset, rule_mode, &regions, &mut sc, None)
        .expect("protect");
    if res.allowed {
        print!("{}", res.output);
    } else {
        eprintln!("WITHHELD: {}", res.reason);
        std::process::exit(3);
    }
}
