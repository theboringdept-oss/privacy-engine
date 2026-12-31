use criterion::{black_box, criterion_group, criterion_main, Criterion};
use privacy_engine_core::decode::{decode_bio_into, interpret_into, CompactFinding, TOTAL_HEADS};
use privacy_engine_core::features::{encode_into, FeatureScratch};
use privacy_engine_core::normalize::normalize;
use privacy_engine_core::rules::{scan_high_precision_into, scan_high_precision_regexset};

const SAMPLE_ASCII: &str = "Please contact Alice Tan at alice.tan@example.invalid or +1 415 555 0192. \
Employee ID: EMP-90012345. Card: 4111-1111-1111-1111. Status: Active for Q4 Review.";

const SAMPLE_UNICODE: &str = "Résumé for José García — ﬁnancial notes: €1,250.00 on 2026-12-30. \
Contact: jose@example.invalid; token sk-abcdefghijklmnopqrstuv.";

fn bench_normalize(c: &mut Criterion) {
    c.bench_function("normalize_ascii_fast_path", |b| {
        b.iter(|| normalize(black_box(SAMPLE_ASCII)).unwrap())
    });
    c.bench_function("normalize_unicode_nfkc", |b| {
        b.iter(|| normalize(black_box(SAMPLE_UNICODE)).unwrap())
    });
}

fn bench_rules(c: &mut Criterion) {
    let mut out = Vec::<CompactFinding>::with_capacity(16);
    c.bench_function("rules_hp_regexset_before", |b| {
        b.iter(|| scan_high_precision_regexset(black_box(SAMPLE_ASCII), &mut out))
    });
    c.bench_function("rules_hp_direct_simd_after", |b| {
        b.iter(|| scan_high_precision_into(black_box(SAMPLE_ASCII), &mut out))
    });
    let clean = "During Q3 Review, the engineering unit focused on cache invalidation inside Vector Core.";
    c.bench_function("rules_hp_clean_regexset_before", |b| {
        b.iter(|| scan_high_precision_regexset(black_box(clean), &mut out))
    });
    c.bench_function("rules_hp_clean_direct_simd_after", |b| {
        b.iter(|| scan_high_precision_into(black_box(clean), &mut out))
    });
}

fn bench_features(c: &mut Criterion) {
    c.bench_function("features_encode_fresh_alloc", |b| {
        b.iter(|| {
            let mut s = FeatureScratch::default();
            encode_into(black_box(SAMPLE_ASCII), &mut s);
            black_box(s.matrix.len())
        })
    });
    let mut scratch = FeatureScratch::with_capacity(160);
    c.bench_function("features_encode_reused_buffer", |b| {
        b.iter(|| {
            encode_into(black_box(SAMPLE_ASCII), &mut scratch);
            black_box(scratch.matrix.len())
        })
    });
}

fn bench_decode(c: &mut Criterion) {
    let n = 64usize;
    let logits = vec![0.1_f32; n * TOTAL_HEADS];
    let locs: Vec<(usize, usize)> = (0..n).map(|i| (i * 5, i * 5 + 4)).collect();
    let mut out = Vec::with_capacity(16);
    c.bench_function("decode_interpret_64_tokens", |b| {
        b.iter(|| interpret_into(black_box(&logits), black_box(&locs), 0.36, 0.86, 0.85, &mut out))
    });
    let labels: Vec<(u8, u8)> = std::iter::once((0u8, 0u8))
        .chain((1u8..36).flat_map(|cat| [(1u8, cat), (2u8, cat)]))
        .collect();
    let bio_logits = vec![0.1_f32; n * labels.len()];
    c.bench_function("decode_bio_64_tokens_71_labels", |b| {
        b.iter(|| decode_bio_into(black_box(&bio_logits), black_box(&locs), &labels, 0.35, 0.85, &mut out))
    });
}

criterion_group!(benches, bench_normalize, bench_rules, bench_features, bench_decode);
criterion_main!(benches);
