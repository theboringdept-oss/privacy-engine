"""Train, calibrate, verify, and export Tier 2 ``base-electra`` ONNX BIO detector.

Fine-tunes a small Apache-2.0 / MIT pretrained encoder (default:
``google/electra-small-discriminator``, 13.5M params, Apache-2.0) into a 71-tag
BIO token classifier matching ``privacy_engine.detectors.NativeTransformerDetector``
(format ``onnx-transformer-v1``). Zero PyTorch required at inference time.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from privacy_engine.detectors.transformer import FORMAT_TRANSFORMER, _validate_labels, decode_bio_logits
from privacy_engine.taxonomy import CATEGORIES

from .data import CRITICAL_CATEGORIES, build_multidomain_splits, build_splits
from .train_nano import _collect_exclude_digests, _collect_exclude_texts, merge_person_spans

LABELS = ["O"] + [f"{p}-{c}" for c in CATEGORIES[1:] for p in ("B", "I")]
_PARSED_LABELS = _validate_labels(LABELS)
_LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}


def _tokenize_doc(rec: dict, tokenizer, max_length: int):
    text = rec["text"]
    if not text.strip():
        return None
    spans = merge_person_spans(text, rec["spans"])
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    max_end = max((tb for ta, tb in offsets if tb > ta), default=0)
    spans = [(a, b, cat) for a, b, cat in spans if b <= max_end]
    labels = [-100] * len(input_ids)
    si = 0
    started: set[int] = set()
    for ti, (ta, tb) in enumerate(offsets):
        if tb <= ta:
            # Special tokens ([CLS], [SEP], [PAD]) stay -100
            continue
        while si < len(spans) and spans[si][1] <= ta:
            si += 1
        if si < len(spans) and ta < spans[si][1] and tb > spans[si][0]:
            cat = spans[si][2]
            prefix = "I" if si in started else "B"
            started.add(si)
            labels[ti] = _LABEL_TO_ID[f"{prefix}-{cat}"]
        else:
            labels[ti] = 0
    tti = enc.get("token_type_ids")
    return (
        np.asarray(input_ids, dtype=np.int64),
        np.asarray(enc["attention_mask"], dtype=np.int64),
        np.asarray(tti, dtype=np.int64) if tti is not None else None,
        np.asarray(labels, dtype=np.int64),
        offsets,
        text,
        spans,
    )


def _tokenize_all(rows: list[dict], tokenizer, max_length: int):
    out = []
    for r in rows:
        item = _tokenize_doc(r, tokenizer, max_length)
        if item is not None:
            out.append(item)
    return out


def _collate(batch, pad_id: int, use_tti: bool, torch):
    bsz = len(batch)
    max_len = max(len(item[0]) for item in batch)
    ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
    mask = np.zeros((bsz, max_len), dtype=np.int64)
    tti = np.zeros((bsz, max_len), dtype=np.int64) if use_tti else None
    labels = np.full((bsz, max_len), -100, dtype=np.int64)
    for i, (inp, m, t, y, _off, _txt, _sp) in enumerate(batch):
        L = len(inp)
        ids[i, :L] = inp
        mask[i, :L] = m
        if use_tti and t is not None:
            tti[i, :L] = t
        labels[i, :L] = y
    return (
        torch.from_numpy(ids),
        torch.from_numpy(mask),
        torch.from_numpy(tti) if use_tti else None,
        torch.from_numpy(labels),
    )


def _make_batches(items, batch_size: int, rng: random.Random):
    order = list(range(len(items)))
    rng.shuffle(order)
    order.sort(key=lambda idx: len(items[idx][0]) // 8)
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return [[items[j] for j in b] for b in batches]


def _predict_logits(model, items, pad_id: int, use_tti: bool, torch, *, batch_size: int = 32, use_bf16: bool = False):
    model.eval()
    outputs = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    amp_ctx = (lambda: torch.amp.autocast("cpu", dtype=torch.bfloat16)) if use_bf16 else nullcontext
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [items[i] for i in idxs]
            ids, mask, tti, _y = _collate(batch, pad_id, use_tti, torch)
            with amp_ctx():
                if use_tti:
                    logits = model(input_ids=ids, attention_mask=mask, token_type_ids=tti).logits
                else:
                    logits = model(input_ids=ids, attention_mask=mask).logits
            arr = logits.float().numpy()
            for bi, orig_idx in enumerate(idxs):
                L = len(items[orig_idx][0])
                outputs[orig_idx] = arr[bi, :L].copy()
    return outputs


def _eval_decoded(items, logits_list, *, threshold: float, temperature: float) -> dict:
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
        _inp, _m, _t, _y, offsets, text, spans = item
        found = decode_bio_logits(
            logits, offsets, _PARSED_LABELS, threshold=threshold, temperature=temperature
        )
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
                slen = max(1, b - a)
                is_cov = sum(p_mask[a:b]) >= slen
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


def _export_bundle(
    wrapper,
    tokenizer,
    out_dir: Path,
    *,
    name: str,
    source: str,
    params: int,
    max_length: int,
    stride: int,
    use_tti: bool,
    threshold: float,
    temperature: float,
    quant_ops: list[str] | None,
    torch,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer.json"
    tokenizer.backend_tokenizer.save(str(tok_path))
    tok_digest = sha256(tok_path.read_bytes()).hexdigest()

    fp32_path = out_dir / "detector.onnx"
    sample_ids = torch.ones((1, 16), dtype=torch.long)
    sample_mask = torch.ones((1, 16), dtype=torch.long)
    if use_tti:
        sample_tti = torch.zeros((1, 16), dtype=torch.long)
        inputs = (sample_ids, sample_mask, sample_tti)
        input_names = ["input_ids", "attention_mask", "token_type_ids"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        }
    else:
        inputs = (sample_ids, sample_mask)
        input_names = ["input_ids", "attention_mask"]
        dyn = {
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch", 1: "seq"},
        }

    with torch.no_grad():
        torch.onnx.export(
            wrapper.eval(),
            inputs,
            str(fp32_path),
            dynamo=False,
            input_names=input_names,
            output_names=["logits"],
            opset_version=17,
            dynamic_axes=dyn,
            do_constant_folding=True,
        )

    if quant_ops is not None:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        tmp_fp32 = out_dir / "detector-fp32.tmp.onnx"
        fp32_path.replace(tmp_fp32)
        quantize_dynamic(
            str(tmp_fp32),
            str(fp32_path),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=quant_ops,
        )
        tmp_fp32.unlink()

    digest = sha256(fp32_path.read_bytes()).hexdigest()
    manifest = {
        "name": name,
        "parameters": int(params),
        "format": FORMAT_TRANSFORMER,
        "source": source,
        "labels": LABELS,
        "max_length": int(max_length),
        "stride": int(stride),
        "has_token_type_ids": bool(use_tti),
        "cls_id": tokenizer.cls_token_id,
        "sep_id": tokenizer.sep_token_id,
        "pad_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        "decoder": {"threshold": float(threshold), "temperature": float(temperature)},
        "sha256": digest,
        "tokenizer_sha256": tok_digest,
    }
    raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    (out_dir / "model.json").write_bytes(raw)
    return fp32_path


def _verify_parity(wrapper, onnx_path: Path, vocab_size: int, use_tti: bool, torch, lengths=(8, 64, 160, 256)) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    wrapper.eval()
    max_diff = 0.0
    rng = np.random.default_rng(123)
    for L in lengths:
        ids = rng.integers(5, min(vocab_size, 25000), size=(1, L), dtype=np.int64)
        mask = np.ones((1, L), dtype=np.int64)
        tti = np.zeros((1, L), dtype=np.int64) if use_tti else None
        feed = {"input_ids": ids, "attention_mask": mask}
        with torch.no_grad():
            if use_tti:
                feed["token_type_ids"] = tti
                pt = wrapper(torch.from_numpy(ids), torch.from_numpy(mask), torch.from_numpy(tti)).numpy()
            else:
                pt = wrapper(torch.from_numpy(ids), torch.from_numpy(mask)).numpy()
        (ox,) = sess.run(["logits"], feed)
        max_diff = max(max_diff, float(np.max(np.abs(pt - ox))))
    return max_diff


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default="google/electra-small-discriminator")
    p.add_argument("--revision", default=None, help="Optional Hugging Face revision (e.g. commit SHA or refs/pr/2 for safetensors)")
    p.add_argument("--name", default="base-electra")
    p.add_argument("--openpii-train", type=Path, default=Path("local/artifacts/training-inputs/openpii/train.en.jsonl.gz"))
    p.add_argument("--nem-train", type=Path, default=Path("local/artifacts/training-inputs/nem/train-00000-of-00001.parquet"))
    p.add_argument("--panel-dir", type=Path, default=Path("local/eval/panels"))
    p.add_argument("--out-fp32", type=Path, default=Path("local/models/base-electra-fp32"))
    p.add_argument("--out-i8", type=Path, default=Path("local/models/base-electra-i8"))
    p.add_argument("--n-openpii", type=int, default=6500)
    p.add_argument("--n-nem", type=int, default=6500)
    p.add_argument("--n-clean", type=int, default=3000)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--stride", type=int, default=192)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--encoder-lr", type=float, default=2e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--outside-weight", type=float, default=0.85)
    p.add_argument("--critical-boost", type=float, default=1.20)
    p.add_argument("--org-boost", type=float, default=1.0)
    p.add_argument("--freeze-layers", type=int, default=0)
    p.add_argument("--multi-domain", action="store_true", help="Use MinHash-deduplicated multi-domain permissive sources")
    p.add_argument("--n-gretel-en", type=int, default=3000)
    p.add_argument("--n-gravitee", type=int, default=3500)
    p.add_argument("--n-tamarillo", type=int, default=1500)
    p.add_argument("--n-piitrace", type=int, default=500)
    p.add_argument("--real-clean-path", type=Path, default=None, help="Verified zero-PII real prose JSONL for multi-domain training")
    p.add_argument("--n-real-clean", type=int, default=0)
    p.add_argument("--n-hard-neg", type=int, default=0)
    p.add_argument("--init-from", type=Path, default=None, help="Warm-start pytorch_model.pt for continual fine-tuning")
    p.add_argument("--qat-epochs", type=int, default=0, help="Run N lightweight STE fake-quant QAT epochs before export")
    p.add_argument("--qat-act-clip", type=float, default=12.0, help="Initial symmetric activation clip for QAT fake-quant")
    p.add_argument("--qat-max-docs", type=int, default=0, help="Stride-sample at most N train docs per QAT epoch (0=all)")
    p.add_argument("--bf16", action="store_true", help="Enable CPU bfloat16 autocast (AVX-512 BF16)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261230)
    p.add_argument("--timing-steps", type=int, default=0)
    p.add_argument("--resume", type=Path, default=None, help="Path to per-epoch resume checkpoint (.pt)")
    p.add_argument("--epochs-this-run", type=int, default=0, help="Run at most N epochs in this invocation (0=all remaining)")
    args = p.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForTokenClassification, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    hf_kwargs = {"revision": args.revision} if args.revision else {}
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True, **hf_kwargs)
    cfg = AutoConfig.from_pretrained(
        args.model_id,
        num_labels=len(LABELS),
        id2label={i: lbl for i, lbl in enumerate(LABELS)},
        label2id=_LABEL_TO_ID,
        **hf_kwargs,
    )
    is_modernbert = getattr(cfg, "model_type", "") == "modernbert"
    load_kwargs = dict(hf_kwargs)
    if is_modernbert:
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        load_kwargs["attn_implementation"] = "eager"
    if args.init_from is not None:
        model = AutoModelForTokenClassification.from_config(cfg, attn_implementation="eager" if is_modernbert else None)
        state = torch.load(args.init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        print(f"Warm-started weights from {args.init_from} ({len(state)} tensors)", flush=True)
    else:
        model = AutoModelForTokenClassification.from_pretrained(
            args.model_id, config=cfg, ignore_mismatched_sizes=True, use_safetensors=True, **load_kwargs
        )
        if is_modernbert:
            # ModernBertForTokenClassification drops decoder.weight and leaves tok_embeddings random.
            from transformers import AutoModelForMaskedLM

            mlm = AutoModelForMaskedLM.from_pretrained(args.model_id, use_safetensors=True, **hf_kwargs)
            with torch.no_grad():
                src_emb = mlm.model.embeddings.tok_embeddings.weight
                dst_emb = model.model.embeddings.tok_embeddings.weight
                if src_emb.shape != dst_emb.shape:
                    raise RuntimeError(f"Embedding shape mismatch: {src_emb.shape} vs {dst_emb.shape}")
                dst_emb.copy_(src_emb)
                emb_std = float(dst_emb.std().item())
                assert bool((dst_emb == src_emb).all().item()) and emb_std > 0.03, (
                    f"ModernBERT embedding copy failed (std={emb_std:.4f})"
                )
            del mlm
            print(
                f"Copied ModernBERT tied tok_embeddings.weight from MaskedLM (shape={tuple(dst_emb.shape)}, std={emb_std:.4f})",
                flush=True,
            )
    # Detect whether this encoder expects token_type_ids
    use_tti = "token_type_ids" in tokenizer("hello", return_tensors=None)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    if args.freeze_layers > 0:
        for attr in ("electra", "bert", "roberta", "deberta", "model"):
            backbone = getattr(model, attr, None)
            if backbone is not None:
                if hasattr(backbone, "embeddings"):
                    for param in backbone.embeddings.parameters():
                        param.requires_grad = False
                layers = getattr(getattr(backbone, "encoder", None), "layer", None)
                if layers is None:
                    layers = getattr(backbone, "layers", None)
                if layers is not None:
                    for layer in layers[: args.freeze_layers]:
                        for param in layer.parameters():
                            param.requires_grad = False
                break

    total_params = sum(p.numel() for p in model.parameters())
    train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Loaded {args.model_id}: total={total_params:,} trainable={train_params:,} "
        f"use_tti={use_tti} bf16={args.bf16} org_boost={args.org_boost} labels={len(LABELS)}",
        flush=True,
    )

    excl_texts = _collect_exclude_texts(args.panel_dir)
    exclude = {s for s in _collect_exclude_digests(args.panel_dir)}
    if args.multi_domain:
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
            n_dev_per_source=400,
            n_cal_per_source=400,
            n_clean_dev=150,
            n_clean_cal=150,
            seed=args.seed,
        )

    t0 = time.time()
    train_items = _tokenize_all(splits["train"], tokenizer, args.max_length)
    dev_items = _tokenize_all(splits["dev"], tokenizer, args.max_length)
    cal_items = _tokenize_all(splits["cal"], tokenizer, args.max_length)
    print(
        f"Tokenized in {time.time() - t0:.1f}s: train={len(train_items)} dev={len(dev_items)} cal={len(cal_items)}",
        flush=True,
    )

    class_weights = torch.ones(len(LABELS), dtype=torch.float32)
    class_weights[0] = args.outside_weight
    for c in CRITICAL_CATEGORIES:
        class_weights[_LABEL_TO_ID[f"B-{c}"]] = args.critical_boost
        class_weights[_LABEL_TO_ID[f"I-{c}"]] = args.critical_boost
    if args.org_boost != 1.0:
        class_weights[_LABEL_TO_ID["B-organisation"]] = args.org_boost
        class_weights[_LABEL_TO_ID["I-organisation"]] = args.org_boost

    head_params = []
    enc_params = []
    for n, p_ in model.named_parameters():
        if not p_.requires_grad:
            continue
        if "classifier" in n or "head" in n:
            head_params.append(p_)
        else:
            enc_params.append(p_)
    optimizer = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.encoder_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": args.head_lr, "weight_decay": 0.01},
        ]
    )
    steps_per_epoch = max(1, (len(train_items) + args.batch_size - 1) // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_ctx = (lambda: torch.amp.autocast("cpu", dtype=torch.bfloat16)) if args.bf16 else nullcontext

    if args.timing_steps > 0:
        model.train()
        batches = _make_batches(train_items, args.batch_size, rng)
        n = min(args.timing_steps, len(batches))
        # Warm 2 steps first so allocator/oneDNN kernels settle
        for b in batches[: min(2, n)]:
            ids, mask, tti, y = _collate(b, pad_id, use_tti, torch)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = (
                    model(input_ids=ids, attention_mask=mask, token_type_ids=tti).logits
                    if use_tti
                    else model(input_ids=ids, attention_mask=mask).logits
                )
                loss = F.cross_entropy(logits.float().reshape(-1, len(LABELS)), y.reshape(-1), weight=class_weights, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        t_p = time.time()
        for b in batches[:n]:
            ids, mask, tti, y = _collate(b, pad_id, use_tti, torch)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = (
                    model(input_ids=ids, attention_mask=mask, token_type_ids=tti).logits
                    if use_tti
                    else model(input_ids=ids, attention_mask=mask).logits
                )
                loss = F.cross_entropy(logits.float().reshape(-1, len(LABELS)), y.reshape(-1), weight=class_weights, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        elapsed = time.time() - t_p
        sps = elapsed / n
        eta_min = (sps * total_steps) / 60.0
        print(
            f"TIMING PROBE (bf16={args.bf16}): {n} steps in {elapsed:.2f}s ({sps:.3f}s/step), "
            f"steps/epoch={steps_per_epoch}, full {args.epochs}-epoch ETA={eta_min:.2f} min",
            flush=True,
        )
        return

    best_score = -1.0
    best_state = None
    start_epoch = 1
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        best_score = float(ckpt["best_score"])
        best_state = ckpt["best_state"]
        start_epoch = int(ckpt["epoch"]) + 1
        rng.setstate(ckpt["py_rng_state"])
        print(f"Resumed from {args.resume} at epoch {start_epoch}/{args.epochs} (best_score={best_score:.4f})", flush=True)

    ran_epochs = 0
    t_start = time.time()
    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        batches = _make_batches(train_items, args.batch_size, rng)
        loss_sum = 0.0
        te0 = time.time()
        for b in batches:
            ids, mask, tti, y = _collate(b, pad_id, use_tti, torch)
            optimizer.zero_grad(set_to_none=True)
            with amp_ctx():
                logits = (
                    model(input_ids=ids, attention_mask=mask, token_type_ids=tti).logits
                    if use_tti
                    else model(input_ids=ids, attention_mask=mask).logits
                )
                loss = F.cross_entropy(
                    logits.float().reshape(-1, len(LABELS)),
                    y.reshape(-1),
                    weight=class_weights,
                    ignore_index=-100,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
        dev_logits = _predict_logits(model, dev_items, pad_id, use_tti, torch, use_bf16=args.bf16)
        m = _eval_decoded(dev_items, dev_logits, threshold=0.50, temperature=1.0)
        score = 0.45 * m["char_f1"] + 0.25 * m["span_cov"] + 0.20 * m["crit_cov"] + 0.10 * m["clean_ok"]
        print(
            f"Epoch {ep}/{args.epochs} ({time.time() - te0:.1f}s) loss={loss_sum / len(batches):.4f} | "
            f"dev span={m['span_cov']:.3f} crit={m['crit_cov']:.3f} clean={m['clean_ok']:.3f} "
            f"f1={m['char_f1']:.3f} (P={m['char_prec']:.3f} R={m['char_rec']:.3f}) score={score:.4f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if args.resume is not None:
            args.resume.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "epoch": ep,
                    "best_score": best_score,
                    "best_state": best_state,
                    "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "py_rng_state": rng.getstate(),
                },
                args.resume,
            )
            print(f"Saved resume checkpoint {args.resume} (epoch={ep})", flush=True)
        ran_epochs += 1
        if args.epochs_this_run > 0 and ran_epochs >= args.epochs_this_run:
            print(f"Stopping cleanly after epoch {ep}/{args.epochs} (--epochs-this-run={args.epochs_this_run})", flush=True)
            return

    if best_state is None:
        raise RuntimeError("No trained state available for export")
    print(f"Training completed in {(time.time() - t_start) / 60:.2f} min (this run); best dev score={best_score:.4f}", flush=True)
    model.load_state_dict(best_state)
    model.eval()
    args.out_fp32.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.out_fp32 / "pytorch_model.pt")

    # Calibrate decoder threshold & temperature strictly on cal split using best FP32 state.
    cal_logits = _predict_logits(model, cal_items, pad_id, use_tti, torch, use_bf16=False)
    best_cfg = (1.0, 0.50)
    best_obj = -1.0
    best_cm = None
    for temp in (0.85, 1.0, 1.25):
        for thr in (0.35, 0.42, 0.50, 0.58, 0.65, 0.72):
            cm = _eval_decoded(cal_items, cal_logits, threshold=thr, temperature=temp)
            clean_floor_cal = 0.965 if args.n_real_clean > 0 else 0.985
            clean_pen = 0.0 if cm["clean_ok"] >= clean_floor_cal else (clean_floor_cal - cm["clean_ok"]) * 2.0
            obj = 0.40 * cm["char_f1"] + 0.30 * cm["span_cov"] + 0.25 * cm["crit_cov"] + 0.05 * cm["clean_ok"] - clean_pen
            if obj > best_obj:
                best_obj = obj
                best_cfg = (temp, thr)
                best_cm = cm
    temp, thr = best_cfg
    print(f"Calibrated decoder on cal split (FP32): temp={temp} thr={thr} metrics={best_cm}", flush=True)

    src_tag = (
        f"{args.model_id}+openpii+nemotron+gretel_en+gravitee+tamarillo+piitrace+clean"
        if args.multi_domain
        else f"{args.model_id}+openpii+nemotron+clean"
    )

    class Wrapper(torch.nn.Module):
        def __init__(self, m, tti_flag):
            super().__init__()
            self.m = m
            self.tti_flag = tti_flag

        def forward(self, input_ids, attention_mask, token_type_ids=None):
            if self.tti_flag:
                return self.m(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    wrapper = Wrapper(model, use_tti).eval()
    fp32_onnx = _export_bundle(
        wrapper,
        tokenizer,
        args.out_fp32,
        name=f"{args.name}-fp32",
        source=src_tag,
        params=total_params,
        max_length=args.max_length,
        stride=args.stride,
        use_tti=use_tti,
        threshold=thr,
        temperature=temp,
        quant_ops=None,
        torch=torch,
    )
    parity = _verify_parity(wrapper, fp32_onnx, tokenizer.vocab_size, use_tti, torch)
    fp32_size_mb = round(fp32_onnx.stat().st_size / 1e6, 2)
    print(f"FP32 ONNX exported ({fp32_onnx}, {fp32_size_mb} MB), max parity diff={parity:.6f}", flush=True)
    if parity >= 2e-3:
        raise RuntimeError(f"ONNX FP32 parity check failed: max_diff={parity}")

    # Optional lightweight STE fake-quant QAT epochs to tame activation outliers (e.g. ModernBERT GeGLU/RoPE).
    # Note: out_fp32 is already exported from pre-QAT best_state so FP32 is never degraded.
    qat_info = None
    qat_degraded_fp32 = False
    quant_src_onnx = fp32_onnx
    qat_tmp_dir = None
    if args.qat_epochs > 0:
        print(f"Running {args.qat_epochs} lightweight STE fake-quant QAT epoch(s) (act_clip={args.qat_act_clip})...", flush=True)

        class _FakeQuantLinear(torch.nn.Module):
            def __init__(self, lin, act_clip: float):
                super().__init__()
                self.weight = lin.weight
                self.bias = lin.bias
                self.act_clip = float(act_clip)

            def forward(self, x):
                # Symmetric per-tensor activation clip + 8-bit STE fake-quant
                xc = x.clamp(-self.act_clip, self.act_clip)
                xa = xc.detach().abs().amax().clamp_min(1e-6) / 127.0
                xq = xc + (torch.round(xc / xa) * xa - xc).detach()
                # Symmetric per-channel weight 8-bit STE fake-quant
                wa = self.weight.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
                wq = self.weight + (torch.round(self.weight / wa) * wa - self.weight).detach()
                return F.linear(xq, wq, self.bias)

        def _wrap_linears(mod, prefix=""):
            wrapped = 0
            for name, child in list(mod.named_children()):
                full = f"{prefix}.{name}" if prefix else name
                if isinstance(child, torch.nn.Linear):
                    if "classifier" in full or "head" in full or "embeddings" in full:
                        continue
                    # Skip frozen layers to avoid useless overhead
                    if not child.weight.requires_grad:
                        continue
                    setattr(mod, name, _FakeQuantLinear(child, args.qat_act_clip))
                    wrapped += 1
                else:
                    wrapped += _wrap_linears(child, full)
            return wrapped

        def _unwrap_linears(mod):
            for name, child in list(mod.named_children()):
                if isinstance(child, _FakeQuantLinear):
                    lin = torch.nn.Linear(child.weight.shape[1], child.weight.shape[0], bias=child.bias is not None)
                    lin.weight = child.weight
                    lin.bias = child.bias
                    setattr(mod, name, lin)
                else:
                    _unwrap_linears(child)

        n_wrapped = _wrap_linears(model)
        qat_opt = torch.optim.AdamW(
            [p_ for p_ in model.parameters() if p_.requires_grad],
            lr=args.encoder_lr * 0.25,
            weight_decay=0.01,
        )
        print(f"QAT wrapped {n_wrapped} trainable encoder Linear layers", flush=True)
        if args.qat_max_docs > 0 and args.qat_max_docs < len(train_items):
            q_step = max(1, len(train_items) // args.qat_max_docs)
            qat_items = train_items[::q_step][: args.qat_max_docs]
        else:
            qat_items = train_items
        print(f"QAT dataset size: {len(qat_items)} docs (from {len(train_items)})", flush=True)
        for qep in range(1, args.qat_epochs + 1):
            model.train()
            q_batches = _make_batches(qat_items, args.batch_size, rng)
            q_loss = 0.0
            tq0 = time.time()
            for b in q_batches:
                ids, mask, tti, y = _collate(b, pad_id, use_tti, torch)
                qat_opt.zero_grad(set_to_none=True)
                logits = (
                    model(input_ids=ids, attention_mask=mask, token_type_ids=tti).logits
                    if use_tti
                    else model(input_ids=ids, attention_mask=mask).logits
                )
                loss = F.cross_entropy(
                    logits.float().reshape(-1, len(LABELS)),
                    y.reshape(-1),
                    weight=class_weights,
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                qat_opt.step()
                q_loss += float(loss.item())
            dev_q = _predict_logits(model, dev_items, pad_id, use_tti, torch, use_bf16=False)
            mq = _eval_decoded(dev_items, dev_q, threshold=0.50, temperature=1.0)
            q_score = 0.45 * mq["char_f1"] + 0.25 * mq["span_cov"] + 0.20 * mq["crit_cov"] + 0.10 * mq["clean_ok"]
            print(
                f"QAT Epoch {qep}/{args.qat_epochs} ({time.time() - tq0:.1f}s) loss={q_loss/len(q_batches):.4f} | "
                f"dev span={mq['span_cov']:.3f} crit={mq['crit_cov']:.3f} clean={mq['clean_ok']:.3f} "
                f"f1={mq['char_f1']:.3f} score={q_score:.4f}",
                flush=True,
            )
            qat_info = {**mq, "score": q_score}
        _unwrap_linears(model)
        model.eval()
        torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, args.out_fp32 / "pytorch_model_qat.pt")
        if qat_info is not None and qat_info["score"] < best_score - 0.010:
            qat_degraded_fp32 = True
            print(
                f"WARNING: QAT dev score ({qat_info['score']:.4f}) dropped >0.010 below FP32 best ({best_score:.4f}); "
                f"out_fp32 remains pre-QAT, INT8 candidates will be exported from QAT weights.",
                flush=True,
            )
        qat_tmp_dir = args.out_i8.parent / f".{args.out_i8.name}-qat-src"
        if qat_tmp_dir.exists():
            shutil.rmtree(qat_tmp_dir)
        quant_src_onnx = _export_bundle(
            Wrapper(model, use_tti).eval(),
            tokenizer,
            qat_tmp_dir,
            name=f"{args.name}-qat-src",
            source=src_tag,
            params=total_params,
            max_length=args.max_length,
            stride=args.stride,
            use_tti=use_tti,
            threshold=thr,
            temperature=temp,
            quant_ops=None,
            torch=torch,
        )

    # Export and compare INT8 candidates on cal split:
    # 1) Static Per-Channel QDQ INT8, 2) Selective Dynamic INT8, 3) MatMul Dynamic, 4) MatMul+Gather Dynamic.
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_dynamic,
        quantize_static,
    )

    def _eval_onnx_cal(onnx_file: Path):
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        outs = []
        for item in cal_items:
            inp, m, t = item[0], item[1], item[2]
            feed = {"input_ids": inp[None], "attention_mask": m[None]}
            if use_tti:
                feed["token_type_ids"] = t[None]
            (out,) = sess.run(["logits"], feed)
            outs.append(out[0])
        return _eval_decoded(cal_items, outs, threshold=thr, temperature=temp)

    def _write_i8_manifest(dest_dir: Path, onnx_path: Path):
        dest_dir.mkdir(parents=True, exist_ok=True)
        tok_path = dest_dir / "tokenizer.json"
        if not tok_path.exists():
            shutil.copy2(args.out_fp32 / "tokenizer.json", tok_path)
        meta = {
            "name": f"{args.name}-i8",
            "parameters": int(total_params),
            "format": FORMAT_TRANSFORMER,
            "source": src_tag,
            "labels": LABELS,
            "max_length": int(args.max_length),
            "stride": int(args.stride),
            "has_token_type_ids": bool(use_tti),
            "cls_id": tokenizer.cls_token_id,
            "sep_id": tokenizer.sep_token_id,
            "pad_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
            "decoder": {"threshold": float(thr), "temperature": float(temp)},
            "sha256": sha256(onnx_path.read_bytes()).hexdigest(),
            "tokenizer_sha256": sha256(tok_path.read_bytes()).hexdigest(),
        }
        (dest_dir / "model.json").write_bytes(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))

    # Find sensitive nodes (classifier/head + ModernBERT Wo/mlp_out) to optionally exclude.
    g_model = onnx.load(str(quant_src_onnx))
    exclude_head = [
        n.name for n in g_model.graph.node
        if n.name and any(k in n.name.lower() for k in ("classifier", "/head", "score"))
    ]
    exclude_sensitive = list({
        n.name for n in g_model.graph.node
        if n.name and any(k in n.name.lower() for k in ("classifier", "/head", "wo", "mlp/wo", "output/dense"))
    })

    cand_root = args.out_i8.parent / f".{args.out_i8.name}-cands"
    if cand_root.exists():
        shutil.rmtree(cand_root)
    cand_root.mkdir(parents=True, exist_ok=True)
    candidates: dict[str, dict] = {}

    def _try_candidate(label: str, build_fn):
        c_onnx = cand_root / f"{label}.onnx"
        try:
            build_fn(c_onnx)
            m = _eval_onnx_cal(c_onnx)
            sz = round(c_onnx.stat().st_size / 1e6, 2)
            candidates[label] = {"size_mb": sz, **m, "_path": str(c_onnx)}
            print(f"INT8 candidate {label:22s}: {sz:5.2f} MB | span={m['span_cov']:.4f} crit={m['crit_cov']:.4f} clean={m['clean_ok']:.4f} f1={m['char_f1']:.4f}", flush=True)
        except Exception as exc:
            candidates[label] = {"error": str(exc)[:240]}
            print(f"INT8 candidate {label:22s}: FAILED ({exc})", flush=True)

    # 1) Static Per-Channel QDQ INT8 using 200 evenly stride-sampled cal samples (fixed len 128 for Percentile histogramming)
    class _CalReader(CalibrationDataReader):
        def __init__(self, rows, fixed_len: int = 128):
            self._rows = rows
            self._fixed_len = fixed_len
            self._idx = 0

        def get_next(self):
            if self._idx >= len(self._rows):
                return None
            item = self._rows[self._idx]
            self._idx += 1
            L = min(len(item[0]), self._fixed_len)
            inp = np.full((1, self._fixed_len), pad_id, dtype=np.int64)
            msk = np.zeros((1, self._fixed_len), dtype=np.int64)
            inp[0, :L] = item[0][:L]
            msk[0, :L] = item[1][:L]
            feed = {"input_ids": inp, "attention_mask": msk}
            if use_tti:
                tti = np.zeros((1, self._fixed_len), dtype=np.int64)
                tti[0, :L] = item[2][:L]
                feed["token_type_ids"] = tti
            return feed

    step = max(1, len(cal_items) // 200)
    cal_sample = cal_items[::step][:200]
    prep_onnx = cand_root / "fp32-prep.onnx"
    try:
        quant_pre_process(str(quant_src_onnx), str(prep_onnx))
    except Exception:
        shutil.copy2(quant_src_onnx, prep_onnx)

    _try_candidate(
        "static_qdq_p9999",
        lambda dst: quantize_static(
            str(prep_onnx),
            str(dst),
            _CalReader(cal_sample),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.Percentile,
            extra_options={"CalibPercentile": 99.99},
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=exclude_head,
        ),
    )

    # 2) Selective Static QDQ INT8 (exclude classifier + Wo/output projections)
    if exclude_sensitive:
        _try_candidate(
            "static_qdq_selective",
            lambda dst: quantize_static(
                str(prep_onnx),
                str(dst),
                _CalReader(cal_sample),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=CalibrationMethod.Percentile,
                extra_options={
                    "CalibPercentile": 99.99,
                    "ActivationSymmetric": False,
                    "WeightSymmetric": True,
                },
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=exclude_sensitive,
            ),
        )

    # 3) Selective dynamic INT8 (exclude classifier + Wo/output projections)
    if exclude_sensitive:
        _try_candidate(
            "dynamic_selective",
            lambda dst: quantize_dynamic(
                str(quant_src_onnx),
                str(dst),
                per_channel=True,
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul"],
                nodes_to_exclude=exclude_sensitive,
            ),
        )

    # 4) Dynamic INT8 MatMul-only
    _try_candidate(
        "dynamic_matmul",
        lambda dst: quantize_dynamic(
            str(quant_src_onnx),
            str(dst),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=exclude_head,
        ),
    )

    # 5) Dynamic INT8 MatMul+Gather (smallest)
    _try_candidate(
        "dynamic_matmul_gather",
        lambda dst: quantize_dynamic(
            str(quant_src_onnx),
            str(dst),
            per_channel=True,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gather"],
            nodes_to_exclude=exclude_head,
        ),
    )

    # Select smallest valid INT8 within <= 0.008 span_cov & char_f1 drop vs FP32 and clean gate relative to FP32
    valid = {k: v for k, v in candidates.items() if "error" not in v}
    clean_floor = min(0.965 if args.n_real_clean > 0 else 0.990, best_cm["clean_ok"] - 0.005)
    passing = {
        k: v for k, v in valid.items()
        if (best_cm["span_cov"] - v["span_cov"]) <= 0.008
        and (best_cm["char_f1"] - v["char_f1"]) <= 0.008
        and v["clean_ok"] >= clean_floor
    }
    if passing:
        selected_quant = min(passing, key=lambda k: (passing[k]["size_mb"], -passing[k]["char_f1"]))
    else:
        selected_quant = max(valid, key=lambda k: (valid[k]["span_cov"] + valid[k]["char_f1"]))
    chosen_src = Path(valid[selected_quant]["_path"])
    if args.out_i8.exists():
        shutil.rmtree(args.out_i8)
    args.out_i8.mkdir(parents=True, exist_ok=True)
    final_i8 = args.out_i8 / "detector.onnx"
    shutil.move(str(chosen_src), str(final_i8))
    _write_i8_manifest(args.out_i8, final_i8)
    shutil.rmtree(cand_root)
    if qat_tmp_dir is not None and qat_tmp_dir.exists():
        shutil.rmtree(qat_tmp_dir, ignore_errors=True)
    print(f"Selected INT8 candidate '{selected_quant}' -> {args.out_i8} ({valid[selected_quant]['size_mb']} MB, passing={bool(passing)})", flush=True)

    clean_cands = {k: {ck: cv for ck, cv in v.items() if ck != "_path"} for k, v in candidates.items()}
    summary = {
        "model_id": args.model_id,
        "revision": args.revision,
        "multi_domain": args.multi_domain,
        "qat_epochs": args.qat_epochs,
        "qat_act_clip": args.qat_act_clip if args.qat_epochs > 0 else None,
        "qat_degraded_fp32": qat_degraded_fp32,
        "qat_dev": qat_info,
        "params": total_params,
        "trainable_params": train_params,
        "train_docs": len(train_items),
        "dev_docs": len(dev_items),
        "cal_docs": len(cal_items),
        "epochs": args.epochs,
        "bf16": args.bf16,
        "outside_weight": args.outside_weight,
        "critical_boost": args.critical_boost,
        "org_boost": args.org_boost,
        "selected_quant": selected_quant,
        "passed_lossless_gate": bool(passing),
        "decoder": {"threshold": thr, "temperature": temp},
        "fp32_size_mb": fp32_size_mb,
        "cal_fp32": best_cm,
        "int8_candidates": clean_cands,
        "parity_max_diff": parity,
    }
    (args.out_fp32 / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
