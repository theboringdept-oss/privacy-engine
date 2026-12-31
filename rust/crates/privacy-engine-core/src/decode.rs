//! Compact L1-friendly finding representation and logit decoders (`onnx-17` and BIO).

use crate::taxonomy::{role_of_id, CAT_OUTSIDE, CAT_UNKNOWN, ORIGIN_NEURAL};

pub const TAGS: usize = 36;
pub const ROLES_N: usize = 10;
pub const EDGE: usize = 21;
pub const TOTAL_HEADS: usize = TAGS + 1 + ROLES_N + 1 + EDGE; // 69

/// Cache-friendly 24-byte finding (2.6 per 64-byte L1 cache line).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactFinding {
    pub start: u32,
    pub end: u32,
    pub confidence: f32,
    pub risk: f32,
    pub ambiguity: f32,
    pub category: u8,
    pub role: u8,
    pub origin: u8,
    pub _pad: u8,
}

impl CompactFinding {
    #[inline]
    pub fn new(
        start: u32,
        end: u32,
        category: u8,
        confidence: f32,
        origin: u8,
        role: u8,
        risk: f32,
        ambiguity: f32,
    ) -> Self {
        Self {
            start,
            end,
            confidence,
            risk,
            ambiguity,
            category,
            role,
            origin,
            _pad: 0,
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let c = x.clamp(-35.0, 35.0);
    1.0 / (1.0 + (-c).exp())
}

#[inline]
fn softmax_argmax(slice: &[f32], inv_temp: f32) -> (usize, f32, f32) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        let s = v * inv_temp;
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum = 0.0_f32;
    let mut best_i = 0usize;
    let mut best_e = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        let e = (v * inv_temp - max_v).exp();
        sum += e;
        if e > best_e {
            best_e = e;
            best_i = i;
        }
    }
    let inv_sum = 1.0 / sum;
    let mut entropy = 0.0_f32;
    for &v in slice {
        let p = ((v * inv_temp - max_v).exp() * inv_sum).max(1e-10);
        entropy -= p * p.ln();
    }
    (best_i, best_e * inv_sum, (entropy / (slice.len() as f32).ln()).clamp(0.0, 1.0))
}

#[inline]
fn softmax_argmax_fast(slice: &[f32], inv_temp: f32) -> (usize, f32) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        let s = v * inv_temp;
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum = 0.0_f32;
    let mut best_i = 0usize;
    let mut best_e = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        let e = (v * inv_temp - max_v).exp();
        sum += e;
        if e > best_e {
            best_e = e;
            best_i = i;
        }
    }
    (best_i, best_e / sum)
}

/// Center-margin stitching across overlapping windows.
pub fn select_windows(wins: &[(usize, usize)], outputs: &[&[f32]], n: usize, width: usize) -> Vec<f32> {
    let mut result = vec![0.0_f32; n * width];
    let mut best = vec![-1_i32; n];
    for (&(i, j), out) in wins.iter().zip(outputs.iter()) {
        let len = j - i;
        for k in 0..len {
            let margin = k.min(len - 1 - k) as i32;
            if margin > best[i + k] {
                best[i + k] = margin;
                let src = &out[k * width..(k + 1) * width];
                let dst = &mut result[(i + k) * width..(i + k + 1) * width];
                dst.copy_from_slice(src);
            }
        }
    }
    result
}

/// Decode `onnx-17` Tagger logits `(n, 69)` into `CompactFinding` spans using `out` buffer.
pub fn interpret_into(
    logits: &[f32],
    locs: &[(usize, usize)],
    floor: f32,
    risk_cut: f32,
    temperature: f32,
    out: &mut Vec<CompactFinding>,
) {
    out.clear();
    let n = locs.len();
    if n == 0 {
        return;
    }
    let inv_t = 1.0_f32 / temperature;
    let mut tags = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    let mut starts = Vec::with_capacity(n);
    let mut roles = Vec::with_capacity(n);
    let mut risks = Vec::with_capacity(n);
    let mut ambigs = Vec::with_capacity(n);

    let role_off = TAGS + 1;
    let risk_off = role_off + ROLES_N;

    for i in 0..n {
        let row = &logits[i * TOTAL_HEADS..(i + 1) * TOTAL_HEADS];
        let (mut tag, score, amb) = softmax_argmax(&row[..TAGS], inv_t);
        let start_p = sigmoid(row[TAGS]);
        let (role_i, _) = softmax_argmax_fast(&row[role_off..risk_off], 1.0);
        let risk_p = sigmoid(row[risk_off]);

        let unknown = risk_p >= risk_cut && (tag == 0 || score < floor);
        if score < floor {
            tag = CAT_OUTSIDE as usize;
        }
        if unknown {
            tag = CAT_UNKNOWN as usize;
        }
        tags.push(tag as u8);
        scores.push(score);
        starts.push(start_p);
        roles.push(role_i as u8);
        risks.push(risk_p);
        ambigs.push(amb);
    }

    let mut left = 0usize;
    for j in 1..=n {
        if j == n || starts[j] > 0.5 || tags[j] != tags[left] {
            let cat = tags[left];
            if cat != CAT_OUTSIDE {
                let mut conf = f32::INFINITY;
                let mut max_risk = 0.0_f32;
                let mut max_amb = 0.0_f32;
                for k in left..j {
                    if scores[k] < conf {
                        conf = scores[k];
                    }
                    if risks[k] > max_risk {
                        max_risk = risks[k];
                    }
                    if ambigs[k] > max_amb {
                        max_amb = ambigs[k];
                    }
                }
                if cat == CAT_UNKNOWN {
                    conf = conf.min(risks[left]);
                }
                out.push(CompactFinding::new(
                    locs[left].0 as u32,
                    locs[j - 1].1 as u32,
                    cat,
                    conf,
                    ORIGIN_NEURAL,
                    roles[left],
                    max_risk,
                    max_amb,
                ));
            }
            left = j;
        }
    }
}

/// Decode BIO logits `(n, num_labels)` using parsed `(is_b: bool, cat_id: u8)` label table.
/// For `'O'`, pass `(false, 0)`.
pub fn decode_bio_into(
    logits: &[f32],
    offsets: &[(usize, usize)],
    parsed_labels: &[(u8, u8)], // (0=O, 1=B, 2=I; cat_id)
    threshold: f32,
    temperature: f32,
    out: &mut Vec<CompactFinding>,
) {
    out.clear();
    let n = offsets.len();
    if n == 0 {
        return;
    }
    let num_labels = parsed_labels.len();
    let inv_t = 1.0_f32 / temperature;

    let mut cur_start = 0u32;
    let mut cur_end = 0u32;
    let mut cur_cat = CAT_OUTSIDE;
    let mut cur_conf = 1.0_f32;

    let flush = |cs: &mut u32, ce: &mut u32, cc: &mut u8, cf: &mut f32, dst: &mut Vec<CompactFinding>| {
        if *cc != CAT_OUTSIDE && *ce > *cs {
            dst.push(CompactFinding::new(
                *cs,
                *ce,
                *cc,
                *cf,
                ORIGIN_NEURAL,
                role_of_id(*cc),
                0.0,
                0.0,
            ));
        }
        *cc = CAT_OUTSIDE;
        *cf = 1.0;
    };

    for (idx, &(a, b)) in offsets.iter().enumerate() {
        if b <= a {
            flush(&mut cur_start, &mut cur_end, &mut cur_cat, &mut cur_conf, out);
            continue;
        }
        let row = &logits[idx * num_labels..(idx + 1) * num_labels];
        let (tag_i, prob) = softmax_argmax_fast(row, inv_t);
        let (prefix, cat) = parsed_labels[tag_i];
        if prefix == 0 || prob < threshold {
            flush(&mut cur_start, &mut cur_end, &mut cur_cat, &mut cur_conf, out);
            continue;
        }
        if prefix == 1 || cur_cat != cat {
            flush(&mut cur_start, &mut cur_end, &mut cur_cat, &mut cur_conf, out);
            cur_start = a as u32;
            cur_end = b as u32;
            cur_cat = cat;
            cur_conf = prob;
        } else {
            cur_end = b as u32;
            cur_conf = cur_conf.min(prob);
        }
    }
    flush(&mut cur_start, &mut cur_end, &mut cur_cat, &mut cur_conf, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_finding_is_24_bytes() {
        assert_eq!(std::mem::size_of::<CompactFinding>(), 24);
    }
}
