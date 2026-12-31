"""Train, calibrate, verify, and export Tier 1 ``nano-v2`` (3.46M dilated Tagger).

Trains strictly on OpenPII English train + Nemotron-PII train + disjoint clean
PII-free negatives, excluding SHA-256 digests of any held-out evaluation panels.
Calibrates decoder thresholds on the held-out ``cal`` split only, exports both
FP32 and dynamic INT8 ONNX opset-17 graphs with SHA-256 manifests, and checks
PyTorch vs ONNX FP32 parity across multiple sequence lengths.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import time

import numpy as np

from privacy_engine.detectors.decode import interpret
from privacy_engine.detectors.features import LIMIT, WIDTH, encode, split
from privacy_engine.detectors.heads import HEADS, ROLES_N, TAGS
from privacy_engine.taxonomy import CATEGORIES, ROLES, role_of

from .data import CRITICAL_CATEGORIES, build_splits, text_digest
from .export import PRESETS, export_onnx
from .model import build_tagger, nparams

_CAT_TO_ID = {c: i for i, c in enumerate(CATEGORIES)}
_ROLE_TO_ID = {r: i for i, r in enumerate(ROLES)}
_HIGH_RISK = frozenset(CRITICAL_CATEGORIES) | {"unknown_sensitive"}
_LOW_RISK = frozenset(("outside", "date", "time", "money", "currency", "transaction_date", "document_date"))
_HONORIFICS = frozenset(("mr", "mr.", "mrs", "mrs.", "ms", "ms.", "miss", "dr", "dr.", "prof", "prof.", "mister"))


def merge_person_spans(text: str, spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Merge adjacent non-honorific person spans separated only by horizontal whitespace."""
    if len(spans) < 2:
        return spans
    out: list[tuple[int, int, str]] = [spans[0]]
    for a, b, cat in spans[1:]:
        pa, pb, pcat = out[-1]
        if (
            pcat == "person"
            and cat == "person"
            and a > pb
            and text[pb:a].strip(" \t") == ""
            and text[pa:pb].strip().lower() not in _HONORIFICS
            and text[a:b].strip().lower() not in _HONORIFICS
        ):
            out[-1] = (pa, b, "person")
        else:
            out.append((a, b, cat))
    return out


def _featurize_doc(rec: dict, max_tokens: int = LIMIT):
    text = rec["text"]
    loc = split(text)
    if not loc:
        return None
    if len(loc) > max_tokens:
        loc = loc[:max_tokens]
    max_end = loc[-1][1]
    spans = [(a, b, cat) for a, b, cat in merge_person_spans(text, rec["spans"]) if b <= max_end]
    feats = encode(text, loc)
    n = len(loc)
    y_cat = np.zeros(n, dtype=np.int64)
    y_start = np.zeros(n, dtype=np.float32)
    y_role = np.zeros(n, dtype=np.int64)
    y_risk = np.zeros(n, dtype=np.float32)

    si = 0
    started: set[int] = set()
    for ti, (ta, tb) in enumerate(loc):
        while si < len(spans) and spans[si][1] <= ta:
            si += 1
        if si >= len(spans):
            break
        sa, sb, cat = spans[si]
        if ta < sb and tb > sa:
            cid = _CAT_TO_ID.get(cat, 0)
            y_cat[ti] = cid
            y_role[ti] = _ROLE_TO_ID.get(role_of(cat), 0)
            if si not in started:
                y_start[ti] = 1.0
                started.add(si)
            if cat in _HIGH_RISK:
                y_risk[ti] = 1.0
            elif cat not in _LOW_RISK:
                y_risk[ti] = 0.5
    return (feats, y_cat, y_start, y_role, y_risk, loc, text, spans)


def _featurize_all(rows: list[dict], max_tokens: int = LIMIT):
    out = []
    for r in rows:
        item = _featurize_doc(r, max_tokens=max_tokens)
        if item is not None:
            out.append(item)
    return out


def _collate(batch, torch):
    bsz = len(batch)
    max_len = max(item[0].shape[0] for item in batch)
    x = np.zeros((bsz, max_len, WIDTH), dtype=np.int64)
    valid = np.zeros((bsz, max_len), dtype=bool)
    y_cat = np.full((bsz, max_len), -100, dtype=np.int64)
    y_start = np.zeros((bsz, max_len), dtype=np.float32)
    y_role = np.full((bsz, max_len), -100, dtype=np.int64)
    y_risk = np.zeros((bsz, max_len), dtype=np.float32)
    for i, (feats, cat, start, role, risk, _loc, _text, _spans) in enumerate(batch):
        L = feats.shape[0]
        x[i, :L] = feats
        valid[i, :L] = True
        y_cat[i, :L] = cat
        y_start[i, :L] = start
        y_role[i, :L] = role
        y_risk[i, :L] = risk
    return (
        torch.from_numpy(x),
        torch.from_numpy(valid),
        torch.from_numpy(y_cat),
        torch.from_numpy(y_start),
        torch.from_numpy(y_role),
        torch.from_numpy(y_risk),
    )


def _make_batches(items, batch_size: int, rng: random.Random):
    # Bucket-sorted batches minimize padding waste on CPU.
    order = list(range(len(items)))
    rng.shuffle(order)
    order.sort(key=lambda idx: items[idx][0].shape[0] // 8)
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return [[items[j] for j in b] for b in batches]


def _compute_loss(trail, y_cat, y_start, y_role, y_risk, valid, cat_weights, F, torch):
    def single_loss(logits):
        cat_l = logits[:, :, :TAGS]
        start_l = logits[:, :, TAGS]
        role_l = logits[:, :, TAGS + 1 : TAGS + 1 + ROLES_N]
        risk_l = logits[:, :, TAGS + 1 + ROLES_N]
        loss_cat = F.cross_entropy(
            cat_l.reshape(-1, TAGS), y_cat.reshape(-1), weight=cat_weights, ignore_index=-100
        )
        m = valid.float()
        denom = m.sum().clamp_min(1.0)
        loss_start = (F.binary_cross_entropy_with_logits(start_l, y_start, reduction="none") * m).sum() / denom
        loss_role = F.cross_entropy(
            role_l.reshape(-1, ROLES_N), y_role.reshape(-1), ignore_index=-100
        )
        loss_risk = (F.binary_cross_entropy_with_logits(risk_l, y_risk, reduction="none") * m).sum() / denom
        return loss_cat + 0.40 * loss_start + 0.25 * loss_role + 0.30 * loss_risk

    final_loss = single_loss(trail[-1])
    if len(trail) > 1:
        aux = sum(single_loss(t) for t in trail[:-1]) / (len(trail) - 1)
        return 0.65 * final_loss + 0.35 * aux
    return final_loss


def _predict_logits(net, items, torch, batch_size: int = 64):
    net.eval()
    outputs = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: items[i][0].shape[0])
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [items[i] for i in idxs]
            x, valid, *_ = _collate(batch, torch)
            logits = net(x, valid)[-1].numpy().astype(np.float32)
            for bi, orig_idx in enumerate(idxs):
                L = items[orig_idx][0].shape[0]
                outputs[orig_idx] = logits[bi, :L].copy()
    return outputs


def _eval_decoded(items, logits_list, *, floor: float, risk_cut: float, temperature: float) -> dict:
    total_spans = 0
    covered = 0
    crit_total = 0
    crit_cov = 0
    clean_docs = 0
    clean_ok = 0
    gold_chars = 0
    pred_chars = 0
    tp_chars = 0
    for item, logits in zip(items, logits_list):
        _feats, _yc, _ys, _yr, _yk, loc, text, spans = item
        found = interpret(logits, loc, floor=floor, risk_cut=risk_cut, temperature=temperature)
        n = len(text)
        g_mask = [False] * n
        for a, b, _c in spans:
            for k in range(max(0, a), min(n, b)):
                g_mask[k] = True
        p_mask = [False] * n
        for f in found:
            for k in range(max(0, f.start), min(n, f.end)):
                p_mask[k] = True

        if not spans:
            clean_docs += 1
            if not found:
                clean_ok += 1
        else:
            for a, b, cat in spans:
                total_spans += 1
                # Consider covered if >= 80% of span chars are masked by model
                slen = max(1, b - a)
                hit = sum(p_mask[a:b])
                is_cov = hit >= slen  # strict full-span char coverage for calibration
                if is_cov:
                    covered += 1
                if cat in CRITICAL_CATEGORIES:
                    crit_total += 1
                    if is_cov:
                        crit_cov += 1
        for k in range(n):
            if g_mask[k]:
                gold_chars += 1
            if p_mask[k]:
                pred_chars += 1
            if g_mask[k] and p_mask[k]:
                tp_chars += 1

    prec = tp_chars / max(1, pred_chars)
    rec = tp_chars / max(1, gold_chars)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "span_cov": covered / max(1, total_spans),
        "crit_cov": crit_cov / max(1, crit_total),
        "clean_ok": clean_ok / max(1, clean_docs),
        "char_prec": prec,
        "char_rec": rec,
        "char_f1": f1,
    }


def _collect_exclude_texts(panel_dir: Path) -> list[str]:
    texts: list[str] = []
    if not panel_dir.exists():
        return texts
    for p in sorted(panel_dir.glob("panel_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                texts.append(json.loads(line)["text"])
    return texts


def _collect_exclude_digests(panel_dir: Path) -> set[str]:
    return {text_digest(t) for t in _collect_exclude_texts(panel_dir)}


def _verify_onnx_parity(net, onnx_path: Path, torch, lengths=(8, 64, 160)) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    net.eval()
    max_diff = 0.0
    rng = np.random.default_rng(123)
    for L in lengths:
        tok = np.zeros((1, L, WIDTH), dtype=np.int64)
        tok[:, :, 0] = rng.integers(1, 50000, size=(1, L))
        tok[:, :, 1:9] = rng.integers(1, 4096, size=(1, L, 8))
        tok[:, :, 9:] = rng.integers(0, 2, size=(1, L, WIDTH - 9))
        with torch.no_grad():
            pt = net(torch.from_numpy(tok), torch.ones((1, L), dtype=torch.bool))[-1].numpy()
        (ox,) = sess.run(["scores"], {"tokens": tok})
        diff = float(np.max(np.abs(pt - ox)))
        max_diff = max(max_diff, diff)
    return max_diff


def _save_npz(net, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    np.savez(path, **state)


def _export_matmul_only_int8(npz_path: Path, out_dir: Path, cfg, *, name: str, source: str, floor: float, risk_cut: float, temperature: float):
    """Export dynamic INT8 quantizing MatMul only (preserves Embedding Gather tables cleanly)."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from privacy_engine.detectors.features import VERSION
    from .model import load_npz_state

    net = load_npz_state(npz_path, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = out_dir / "detector-fp32.tmp.onnx"
    final_path = out_dir / "detector.onnx"

    class Graph(torch.nn.Module):
        def __init__(self, m, steps):
            super().__init__()
            self.engine = m
            self.passes = steps

        def forward(self, tokens):
            mask = torch.ones_like(tokens[:, :, 0], dtype=torch.bool)
            return self.engine(tokens, mask, steps=self.passes)[-1]

    sample = torch.ones((1, 13, WIDTH), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            Graph(net, cfg.steps).eval(),
            (sample,),
            str(tmp_fp32),
            dynamo=False,
            input_names=["tokens"],
            output_names=["scores"],
            opset_version=17,
            dynamic_axes={"tokens": {0: "batch", 1: "positions"}, "scores": {0: "batch", 1: "positions"}},
            do_constant_folding=True,
        )
    quantize_dynamic(
        str(tmp_fp32),
        str(final_path),
        per_channel=True,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
    )
    tmp_fp32.unlink()
    digest = sha256(final_path.read_bytes()).hexdigest()
    manifest = {
        "name": name,
        "parameters": nparams(net),
        "features": VERSION,
        "format": "onnx-17",
        "input_width": WIDTH,
        "depth": cfg.steps,
        "source": source,
        "categories": list(CATEGORIES),
        "decoder": {"floor": float(floor), "risk_cut": float(risk_cut), "temperature": float(temperature)},
        "sha256": digest,
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (out_dir / "model.json").write_bytes(raw)
    return {"manifest": manifest, "manifest_sha256": sha256(raw).hexdigest(), "onnx": str(final_path)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=tuple(PRESETS), default="large_v2")
    p.add_argument("--openpii-train", type=Path, default=Path("local/artifacts/training-inputs/openpii/train.en.jsonl.gz"))
    p.add_argument("--nem-train", type=Path, default=Path("local/artifacts/training-inputs/nem/train-00000-of-00001.parquet"))
    p.add_argument("--panel-dir", type=Path, default=Path("local/eval/panels"))
    p.add_argument("--out-fp32", type=Path, default=Path("local/models/nano-v2"))
    p.add_argument("--out-i8", type=Path, default=Path("local/models/nano-v2-i8"))
    p.add_argument("--n-openpii", type=int, default=14000)
    p.add_argument("--n-nem", type=int, default=14000)
    p.add_argument("--n-clean", type=int, default=8000)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--outside-weight", type=float, default=0.80)
    p.add_argument("--critical-boost", type=float, default=1.25)
    p.add_argument("--org-boost", type=float, default=1.0)
    p.add_argument("--multi-domain", action="store_true", help="Use MinHash-deduplicated multi-domain permissive sources")
    p.add_argument("--n-gretel-en", type=int, default=3000)
    p.add_argument("--n-gravitee", type=int, default=3500)
    p.add_argument("--n-tamarillo", type=int, default=1500)
    p.add_argument("--n-piitrace", type=int, default=500)
    p.add_argument("--real-clean-path", type=Path, default=None)
    p.add_argument("--n-real-clean", type=int, default=0)
    p.add_argument("--n-hard-neg", type=int, default=0)
    p.add_argument("--name", default=None, help="Override exported model base name")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--timing-steps", type=int, default=0, help="If >0, run N steps and exit with ETA")
    args = p.parse_args(argv)

    import torch
    import torch.nn.functional as F

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    cfg = PRESETS[args.preset]
    excl_texts = _collect_exclude_texts(args.panel_dir)
    exclude = {text_digest(t) for t in excl_texts}
    print(f"Excluding {len(exclude)} held-out evaluation panel digests (+ MinHash if multi-domain)", flush=True)

    if args.multi_domain:
        from .data import build_multidomain_splits

        splits = build_multidomain_splits(
            exclude_texts=excl_texts,
            openpii_train_path=args.openpii_train,
            nem_train_path=args.nem_train,
            gretel_en_path=Path("local/datasets/train/gretel_en_train.parquet"),
            gravitee_path=Path("local/datasets/train/gravitee_pii.parquet"),
            tamarillo_path=Path("local/datasets/train/tamarillo_qwen3_train.jsonl"),
            piitrace_path=Path("local/datasets/train/piitrace_train.parquet"),
            real_clean_path=args.real_clean_path,
            n_openpii=args.n_openpii,
            n_nem=args.n_nem,
            n_gretel_en=args.n_gretel_en,
            n_gravitee=args.n_gravitee,
            n_tamarillo=args.n_tamarillo,
            n_piitrace=args.n_piitrace,
            n_clean=args.n_clean,
            n_real_clean=args.n_real_clean,
            n_hard_neg=args.n_hard_neg,
            n_dev_per_source=150,
            n_cal_per_source=150,
            n_clean_dev=150,
            n_clean_cal=150,
            seed=args.seed,
        )
    else:
        splits = build_splits(
            openpii_train_path=args.openpii_train,
            nem_train_path=args.nem_train,
            exclude_digests=exclude,
            n_openpii_train=args.n_openpii,
            n_nem_train=args.n_nem,
            n_clean_train=args.n_clean,
            n_dev_per_source=500,
            n_cal_per_source=500,
            n_clean_dev=200,
            n_clean_cal=200,
            seed=args.seed,
        )
    t_feat = time.time()
    train_items = _featurize_all(splits["train"])
    dev_items = _featurize_all(splits["dev"])
    cal_items = _featurize_all(splits["cal"])
    print(
        f"Featurized in {time.time() - t_feat:.1f}s: train={len(train_items)} dev={len(dev_items)} cal={len(cal_items)}",
        flush=True,
    )

    net = build_tagger(cfg)
    print(f"Model {args.preset}: {nparams(net):,} params, dilations={cfg.dilations}", flush=True)

    weights = torch.ones(TAGS, dtype=torch.float32)
    weights[0] = args.outside_weight
    for c in CRITICAL_CATEGORIES:
        weights[_CAT_TO_ID[c]] = args.critical_boost
    if args.org_boost != 1.0:
        weights[_CAT_TO_ID["organisation"]] = args.org_boost

    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if args.timing_steps > 0:
        net.train()
        batches = _make_batches(train_items, args.batch_size, rng)
        t0 = time.time()
        n = min(args.timing_steps, len(batches))
        for b in batches[:n]:
            x, valid, yc, ys, yr, yk = _collate(b, torch)
            optimizer.zero_grad(set_to_none=True)
            trail = net(x, valid)
            loss = _compute_loss(trail, yc, ys, yr, yk, valid, weights, F, torch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        elapsed = time.time() - t0
        sec_per_step = elapsed / n
        eta_min = (sec_per_step * total_steps) / 60.0
        print(
            f"TIMING PROBE: {n} steps in {elapsed:.2f}s ({sec_per_step:.3f}s/step), "
            f"steps/epoch={steps_per_epoch}, full {args.epochs}-epoch ETA={eta_min:.2f} min",
            flush=True,
        )
        return

    best_score = -1.0
    best_state = None
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        batches = _make_batches(train_items, args.batch_size, rng)
        loss_sum = 0.0
        te0 = time.time()
        for b in batches:
            x, valid, yc, ys, yr, yk = _collate(b, torch)
            optimizer.zero_grad(set_to_none=True)
            trail = net(x, valid)
            loss = _compute_loss(trail, yc, ys, yr, yk, valid, weights, F, torch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
        dev_logits = _predict_logits(net, dev_items, torch)
        m = _eval_decoded(dev_items, dev_logits, floor=0.45, risk_cut=0.80, temperature=1.0)
        # Composite dev score balancing span recall, char F1, and clean-text specificity.
        score = 0.40 * m["char_f1"] + 0.30 * m["span_cov"] + 0.20 * m["crit_cov"] + 0.10 * m["clean_ok"]
        print(
            f"Epoch {ep}/{args.epochs} ({time.time() - te0:.1f}s) loss={loss_sum / len(batches):.4f} | "
            f"dev span={m['span_cov']:.3f} crit={m['crit_cov']:.3f} clean={m['clean_ok']:.3f} "
            f"f1={m['char_f1']:.3f} (P={m['char_prec']:.3f} R={m['char_rec']:.3f}) score={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    print(f"Training completed in {(time.time() - t_start) / 60:.2f} min; best dev score={best_score:.4f}", flush=True)
    net.load_state_dict(best_state)
    weights_path = args.out_fp32 / "weights.npz"
    _save_npz(net, weights_path)

    # Calibrate decoder strictly on cal split.
    cal_logits = _predict_logits(net, cal_items, torch)
    best_cfg = (1.0, 0.45, 0.85)
    best_cal_obj = -1.0
    best_cal_metrics = None
    for temp in (0.85, 1.0, 1.2):
        for floor in (0.36, 0.42, 0.48, 0.54, 0.60, 0.66):
            for rcut in (0.78, 0.86, 0.92, 0.96):
                cm = _eval_decoded(cal_items, cal_logits, floor=floor, risk_cut=rcut, temperature=temp)
                # Prefer high clean specificity (>=0.985) and strong F1/coverage.
                clean_floor_cal = 0.920 if args.n_real_clean > 0 else 0.985
                clean_pen = 0.0 if cm["clean_ok"] >= clean_floor_cal else (clean_floor_cal - cm["clean_ok"]) * 1.5
                obj = 0.40 * cm["char_f1"] + 0.30 * cm["span_cov"] + 0.25 * cm["crit_cov"] + 0.05 * cm["clean_ok"] - clean_pen
                if obj > best_cal_obj:
                    best_cal_obj = obj
                    best_cfg = (temp, floor, rcut)
                    best_cal_metrics = cm
    temp, floor, rcut = best_cfg
    print(f"Calibrated decoder on cal split: temp={temp} floor={floor} risk_cut={rcut} metrics={best_cal_metrics}", flush=True)

    base_name = args.name or f"nano-v2-{args.preset}"
    src_tag = "openpii+nemotron+gretel_en+gravitee+tamarillo+piitrace+clean" if args.multi_domain else "openpii+nemotron+clean"
    fp32_info = export_onnx(
        weights_path,
        args.out_fp32,
        cfg,
        name=base_name,
        source=src_tag,
        floor=floor,
        risk_cut=rcut,
        temperature=temp,
        quantize_int8=False,
    )
    parity = _verify_onnx_parity(net, args.out_fp32 / "detector.onnx", torch)
    print(f"FP32 ONNX exported ({fp32_info['onnx']}), max parity diff={parity:.6f}", flush=True)
    if parity >= 2e-3:
        raise RuntimeError(f"ONNX FP32 parity check failed: max_diff={parity}")

    # Export MatMul+Gather INT8 and MatMul-only INT8, pick the better on cal split.
    tmp_mm = args.out_i8.parent / (args.out_i8.name + "-mm")
    export_onnx(
        weights_path,
        args.out_i8,
        cfg,
        name=f"{base_name}-i8",
        source=src_tag,
        floor=floor,
        risk_cut=rcut,
        temperature=temp,
        quantize_int8=True,
    )
    _export_matmul_only_int8(
        weights_path,
        tmp_mm,
        cfg,
        name=f"{base_name}-i8",
        source=src_tag,
        floor=floor,
        risk_cut=rcut,
        temperature=temp,
    )
    import onnxruntime as ort
    import shutil

    def _eval_onnx_cal(onnx_file: Path):
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        outs = []
        for item in cal_items:
            (out,) = sess.run(["scores"], {"tokens": item[0][None]})
            outs.append(out[0])
        return _eval_decoded(cal_items, outs, floor=floor, risk_cut=rcut, temperature=temp)

    m_full = _eval_onnx_cal(args.out_i8 / "detector.onnx")
    m_mm = _eval_onnx_cal(tmp_mm / "detector.onnx")
    print(f"INT8 MatMul+Gather cal={m_full}", flush=True)
    print(f"INT8 MatMul-only   cal={m_mm}", flush=True)
    # Keep MatMul+Gather only if within 0.01 char_f1 of MatMul-only; otherwise prefer MatMul-only.
    if m_full["char_f1"] + 0.01 >= m_mm["char_f1"]:
        shutil.rmtree(tmp_mm)
        print(f"Selected MatMul+Gather INT8 -> {args.out_i8}", flush=True)
    else:
        shutil.rmtree(args.out_i8)
        tmp_mm.rename(args.out_i8)
        print(f"Selected MatMul-only INT8 -> {args.out_i8}", flush=True)

    meta_summary = {
        "preset": args.preset,
        "params": nparams(net),
        "train_docs": len(train_items),
        "dev_docs": len(dev_items),
        "cal_docs": len(cal_items),
        "epochs": args.epochs,
        "outside_weight": args.outside_weight,
        "critical_boost": args.critical_boost,
        "decoder": {"temperature": temp, "floor": floor, "risk_cut": rcut},
        "cal_fp32": best_cal_metrics,
        "cal_i8_full": m_full,
        "cal_i8_mm": m_mm,
        "parity_max_diff": parity,
    }
    (args.out_fp32 / "train_summary.json").write_text(json.dumps(meta_summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
