"""Unified 3-panel public PII evaluation suite with isolated subprocess measurement.

Panels (fixed seed 20261230, written once to ``local/eval/panels/``):
  * Panel A — In-distribution held-out (500 docs): 250 OpenPII val + 250 Nemotron test
  * Panel B — OOD finance prose (500 docs): Gretel synthetic_pii_finance_multilingual test
  * Panel C — Clean PII-free prose (200 docs): diverse zero-PII English paragraphs
    with tricky capitalized product/title phrases (disjoint from training negatives!)

Each system runs in its own fresh subprocess so load time, CPU p50/p95, and Peak RSS
MB are uncontaminated across comparators.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import resource
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.data import CRITICAL_CATEGORIES, _clean_spans, iter_nemotron, iter_openpii, load_gretel, map_label

PANEL_FILES = (
    ("panel_a", "panel_a_indist.jsonl"),
    ("panel_b", "panel_b_gretel.jsonl"),
    ("panel_c", "panel_c_clean.jsonl"),
    ("panel_d", "panel_d_hard.jsonl"),
    ("panel_e", "panel_e_cee.jsonl"),
    ("panel_f", "panel_f_agent.jsonl"),
    ("panel_g", "panel_g_real_clean.jsonl"),
    ("panel_h", "panel_h_fresh_clean.jsonl"),
)

# ---------------------------------------------------------------------------
# Panel C: 200 Clean PII-Free Prose Docs (STRICTLY DISJOINT domains/vocab
# from training/data.py clean negatives!).
# ---------------------------------------------------------------------------

_PC_DOMAINS = (
    ("Project Atlas", "Cloud Storage", "Apple Silicon", "Solar Grid", "Ocean Atlas"),
    ("Apex Console", "Horizon Portal", "Meridian Desk", "Summit Studio", "Beacon Core"),
    ("Northbound API", "Ledger View", "Draft Workspace", "Signal Bridge", "Prism Analytics"),
    ("Orbit Runtime", "Carbon Tracker", "Harbor Sync", "Delta Reports", "Loom Editor"),
)
_PC_ITEMS = (
    "invoice template formatting", "multi-region failover", "browser keyboard shortcuts",
    "annual budget variance", "accessibility contrast ratios", "quarterly churn trends",
    "dark mode color palettes", "markdown table rendering", "offline draft saving",
    "sidebar navigation order", "chart axis scaling", "search relevance ranking",
    "battery charge curves", "thermal throttling limits", "mobile gesture navigation",
    "document version history", "API pagination limits", "webhook retry policies",
    "localization string fallbacks", "container image layering", "backup retention schedules",
    "audit export formatting", "dashboard widget layouts", "pricing tier comparisons",
)
_PC_ROLES = (
    "support desk", "product team", "finance committee", "operations group",
    "release board", "design guild", "editorial staff", "quality team",
)
_PC_WINDOWS = (
    "Tuesday Morning", "Friday Afternoon", "Next Quarter", "Autumn Release",
    "Phase Two", "Version 3.12", "Fiscal Year 2027", "Week Four",
)
_PC_TEMPLATES = (
    "Contact {role} with {proj} updates for {win}. "
    "The latest notes cover {item} and general {item2} improvements.",
    "Order Status: Pending | Feature: {proj} | Target: {win}. "
    "All checks passed on {item}; no manual override is needed.",
    "Account Settings now include toggle controls for {item}. "
    "Users on {proj} can preview {item2} without restarting.",
    "Q4 Margin commentary: operating expenses declined slightly after migrating {item} "
    "onto {proj}. Expectations for {win} remain conservative.",
    "Legal Policy Draft — Section 4: Access to {proj} requires standard review by the {role}. "
    "Changes affecting {item} take effect during {win}.",
    "API Reference: GET /v2/status returns HTTP 200 with payload format JSON. "
    "Refer to {proj} documentation for {item} and {item2} limits.",
    "FAQ: Does {proj} support {item} out of the box? "
    "Yes. Enable it under Account Settings and consult the {role} guide for {win}.",
    "Product Announcement: Introducing {proj} for {win}. "
    "Early testing shows cleaner {item} and faster {item2} across desktop environments.",
    "| Component | Owner | Milestone | Status |\n"
    "| {proj} | {role} | {win} | Ready |\n"
    "Scope includes {item} and documentation for {item2}.",
    "Release Briefing ({win}): The {role} signed off on {proj}. "
    "Please verify {item} on staging and watch {item2} metrics after launch.",
)


def generate_panel_c_clean(count: int = 200, *, seed: int = 20261230) -> list[dict]:
    rng = random.Random(seed)
    all_projs = [p for group in _PC_DOMAINS for p in group]
    out = []
    for i in range(count):
        tmpl = _PC_TEMPLATES[i % len(_PC_TEMPLATES)]
        it1, it2 = rng.sample(_PC_ITEMS, 2)
        text = tmpl.format(
            proj=rng.choice(all_projs),
            item=it1,
            item2=it2,
            role=rng.choice(_PC_ROLES),
            win=rng.choice(_PC_WINDOWS),
        )
        out.append({"text": text, "spans": [], "source": "clean_eval"})
    return out


def _norm_rec(text: str, raw_spans: list[tuple[int, int, str]], source: str) -> dict:
    cleaned = _clean_spans(text, raw_spans)
    return {
        "text": text,
        "spans": [{"start": a, "end": b, "value": text[a:b], "label": c} for a, b, c in cleaned],
        "source": source,
    }


def _extract_oss_clean_paragraphs(limit: int = 160) -> list[str]:
    bad_markers = (
        "@", "example.com", "example.invalid", "alice", "bob", "charlie", "john", "jane",
        "s1234567x", "4111", "sk-", "ghp_", "eyj", "emp-", "p998877", "987-65", "123-45",
        "555-", "http://", "https://", "```", "|---", "file://", "+1 ", "+65", "[[pe:",
    )
    paras: list[str] = []
    seen: set[str] = set()
    for md in sorted(Path("oss").rglob("*.md")):
        if md.name == "RESULTS.md":
            continue
        in_code = False
        buf: list[str] = []
        for raw_line in md.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if line.startswith("```"):
                in_code = not in_code
                buf = []
                continue
            if in_code:
                continue
            if not line or line.startswith(("#", "|", ">", "![")):
                if buf:
                    joined = " ".join(buf)
                    buf = []
                    low = joined.lower()
                    if 50 <= len(joined) <= 500 and not any(b in low for b in bad_markers) and joined not in seen:
                        seen.add(joined)
                        paras.append(joined)
                continue
            if line.startswith(("- ", "* ")):
                line = line[2:].strip()
            buf.append(line)
        if buf:
            joined = " ".join(buf)
            low = joined.lower()
            if 50 <= len(joined) <= 500 and not any(b in low for b in bad_markers) and joined not in seen:
                seen.add(joined)
                paras.append(joined)
    # Strip markdown links `[text](url)` -> `text` and inline backticks lightly
    import re as _re
    cleaned = []
    for p in paras:
        p = _re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", p)
        p = p.replace("**", "").replace("`", "")
        if 45 <= len(p) <= 480:
            cleaned.append(p)
    return cleaned[:limit]


def _write_jsonl(path: Path, rows: list[dict]):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"Wrote {path}: {len(rows)} docs ({sum(len(r['spans']) for r in rows)} spans)")


def build_panels(out_dir: Path, *, seed: int = 20261230) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: out_dir / fn for k, fn in PANEL_FILES}
    rng = random.Random(seed)

    if not paths["panel_a"].exists():
        op_val = list(
            iter_openpii(
                Path("local/artifacts/training-inputs/openpii/validation.en.jsonl.gz"),
                max_rows=5000,
                max_chars=1600,
            )
        )
        rng.shuffle(op_val)
        op_sample = [_norm_rec(r["text"], r["spans"], "openpii_val") for r in op_val if r["spans"]][:250]
        nm_test = list(
            iter_nemotron(
                Path("local/artifacts/training-inputs/nem/test-00000-of-00001.parquet"),
                max_rows=1000,
                max_chars=1600,
                seed=seed,
            )
        )
        nm_sample = [_norm_rec(r["text"], r["spans"], "nemotron_test") for r in nm_test if r["spans"]][:250]
        _write_jsonl(paths["panel_a"], op_sample + nm_sample)

    if not paths["panel_b"].exists():
        panel_b = load_gretel(Path("local/eval/gretel_en_test.parquet"), max_rows=500, seed=seed)
        _write_jsonl(paths["panel_b"], panel_b)

    if not paths["panel_c"].exists():
        _write_jsonl(paths["panel_c"], generate_panel_c_clean(200, seed=seed))

    hold = Path("local/datasets/holdouts")
    if not paths["panel_d"].exists() and (hold / "pii_span_hard_test.jsonl").exists():
        rows = [json.loads(l) for l in (hold / "pii_span_hard_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        panel_d = []
        for r in rows:
            txt = r["text"]
            raw = []
            for e in r.get("entities", []):
                a, b = int(e["start"]), int(e["end"])
                cat = map_label(str(e["label"]), txt[a:b])
                if cat is not None:
                    raw.append((a, b, cat))
            panel_d.append(_norm_rec(txt, raw, "pii_span_hard"))
        _write_jsonl(paths["panel_d"], panel_d)

    if not paths["panel_e"].exists() and (hold / "cee_pii_v02.jsonl").exists():
        rows = [json.loads(l) for l in (hold / "cee_pii_v02.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        en = [r for r in rows if r.get("language") in ("en_uk", "en_us")]
        rng_e = random.Random(seed + 11)
        rng_e.shuffle(en)
        panel_e = []
        for r in en[:400]:
            txt = r["text"]
            raw = []
            for e in r.get("entities", []):
                a, b = int(e["start"]), int(e["end"])
                cat = map_label(str(e["type"]), txt[a:b])
                if cat is not None:
                    raw.append((a, b, cat))
            panel_e.append(_norm_rec(txt, raw, f"cee_{r['language']}"))
        _write_jsonl(paths["panel_e"], panel_e)

    if not paths["panel_f"].exists() and (hold / "tamarillo_phi4_ood_test.jsonl").exists() and (hold / "weio_eval_100.jsonl").exists():
        t_rows = [json.loads(l) for l in (hold / "tamarillo_phi4_ood_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        rng_f = random.Random(seed + 23)
        rng_f.shuffle(t_rows)
        panel_f = []
        for r in t_rows:
            txt = r["text"]
            if len(txt) > 2000:
                continue
            raw = []
            for s in r.get("spans", []):
                a, b = int(s["start"]), int(s["end"])
                cat = map_label(str(s["label"]), txt[a:b])
                if cat is not None:
                    raw.append((a, b, cat))
            rec = _norm_rec(txt, raw, "tamarillo_ood")
            if rec["spans"]:
                panel_f.append(rec)
            if len(panel_f) >= 250:
                break
        w_rows = [json.loads(l) for l in (hold / "weio_eval_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in w_rows:
            txt = r["text"]
            raw = []
            for s in r.get("spans", []):
                a, b = int(s["start"]), int(s["end"])
                cat = map_label(str(s["type"]), txt[a:b])
                if cat is not None:
                    raw.append((a, b, cat))
            panel_f.append(_norm_rec(txt, raw, "weio_eval_100"))
        _write_jsonl(paths["panel_f"], panel_f)

    if not paths["panel_g"].exists() and (hold / "pii_span_hard_test.jsonl").exists():
        panel_g: list[dict] = []
        seen_g: set[str] = set()

        def add_clean(txt: str, src: str):
            t = txt.strip()
            if t and t not in seen_g:
                seen_g.add(t)
                panel_g.append({"text": t, "spans": [], "source": src})

        for r in (json.loads(l) for l in (hold / "pii_span_hard_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()):
            if r.get("hard_negative") or not r.get("entities"):
                add_clean(r["text"], "pii_span_hard_neg")
        if (hold / "weio_eval_100.jsonl").exists():
            for r in (json.loads(l) for l in (hold / "weio_eval_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()):
                if not r.get("should_redact") and not r.get("spans"):
                    add_clean(r["text"], "weio_neg")
        if (hold / "ylemis_india.jsonl").exists():
            for r in (json.loads(l) for l in (hold / "ylemis_india.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()):
                if r.get("language", "").startswith("en") and not r.get("entities"):
                    add_clean(r["text"], "ylemis_en_benign")
        for p in _extract_oss_clean_paragraphs(limit=220):
            if len(panel_g) >= 200:
                break
            add_clean(p, "oss_docs_clean")
        _write_jsonl(paths["panel_g"], panel_g[:200])

    return paths


def _wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n == 0:
        return [0.0, 0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4 * n)) / n) / denom
    return [round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def _score_panel(records: list[dict], run_fn) -> dict:
    times_ms = []
    withheld = 0
    total_spans = 0
    covered_all = 0
    covered_rel = 0
    rel_spans = 0
    crit_total = 0
    crit_cov = 0
    person_total = 0
    person_cov = 0
    person_rel_total = 0
    person_rel_cov = 0
    docs_clean_whole = 0
    clean_unchanged = 0
    total_chars = 0
    fp_chars = 0

    for rec in records:
        text = rec["text"]
        spans = rec.get("spans", [])
        total_chars += len(text)
        gold_mask = [False] * len(text)
        for sp in spans:
            for i in range(max(0, sp["start"]), min(len(text), sp["end"])):
                gold_mask[i] = True

        t0 = time.process_time_ns()
        allowed, output, masked_ranges = run_fn(text)
        t1 = time.process_time_ns()
        times_ms.append((t1 - t0) / 1e6)

        if not allowed:
            withheld += 1
            # Withholding counts as non-exposure for all spans, but NOT clean unchanged!
            total_spans += len(spans)
            covered_all += len(spans)
            for sp in spans:
                lbl = sp["label"]
                if lbl in CRITICAL_CATEGORIES:
                    crit_total += 1
                    crit_cov += 1
                if lbl == "person":
                    person_total += 1
                    person_cov += 1
            docs_clean_whole += 1
            continue

        if not spans and output == text:
            clean_unchanged += 1

        doc_leaked = False
        for sp in spans:
            total_spans += 1
            rel_spans += 1
            val = sp.get("value") or text[sp["start"] : sp["end"]]
            lbl = sp["label"]
            is_cov = (len(val) < 2) or (val not in output)
            if is_cov:
                covered_all += 1
                covered_rel += 1
            else:
                doc_leaked = True
            if lbl in CRITICAL_CATEGORIES:
                crit_total += 1
                if is_cov:
                    crit_cov += 1
            if lbl == "person":
                person_total += 1
                person_rel_total += 1
                if is_cov:
                    person_cov += 1
                    person_rel_cov += 1

        if not doc_leaked:
            docs_clean_whole += 1

        for a, b in masked_ranges:
            for i in range(max(0, a), min(len(text), b)):
                if not gold_mask[i]:
                    fp_chars += 1

    ordered = sorted(times_ms)
    p50 = statistics.median(ordered) if ordered else 0.0
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else 0.0
    unmarked = max(1, total_chars - sum(sp["end"] - sp["start"] for r in records for sp in r.get("spans", [])))
    return {
        "docs": len(records),
        "withheld": withheld,
        "withhold_rate": round(withheld / max(1, len(records)), 4),
        "total_spans": total_spans,
        "span_coverage_all": round(covered_all / max(1, total_spans), 4),
        "span_coverage_released": round(covered_rel / max(1, rel_spans), 4),
        "span_coverage_released_ci95": _wilson(covered_rel, rel_spans),
        "whole_doc_clean": round(docs_clean_whole / max(1, len(records)), 4),
        "critical_total": crit_total,
        "critical_coverage_all": round(crit_cov / max(1, crit_total), 4) if crit_total else None,
        "person_total": person_total,
        "person_coverage_all": round(person_cov / max(1, person_total), 4) if person_total else None,
        "person_coverage_released": (
            round(person_rel_cov / max(1, person_rel_total), 4) if person_rel_total else None
        ),
        "clean_unchanged_rate": (
            round(clean_unchanged / max(1, len(records)), 4) if total_spans == 0 else None
        ),
        "fp_char_rate": round(fp_chars / unmarked, 4),
        "cpu_p50_ms": round(p50, 3),
        "cpu_p95_ms": round(p95, 3),
    }


def _worker(spec: dict, panel_dir: Path) -> dict:
    from privacy_engine import Policy, PrivacyEngine

    kind = spec["kind"]
    t0 = time.process_time_ns()
    if kind == "engine":
        pol = Policy.preset(spec.get("preset", "llm"), rule_mode=spec.get("rule_mode", "auto"))
        eng = PrivacyEngine(policy=pol, model=spec.get("model", "rules"))

        def run_fn(text):
            res = eng.protect(text)
            if not res.allowed:
                return False, "", []
            out = res.require()
            ranges = [(a.entity.start, a.entity.end) for a in res.audit.actions if a.action != "retain"]
            res.session.close()
            return True, out, ranges

        # Warmup
        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "presidio":
        from presidio_analyzer import AnalyzerEngine

        spacy_model = spec.get("spacy_model")
        if spacy_model:
            from presidio_analyzer.nlp_engine import NlpEngineProvider

            provider = NlpEngineProvider(
                nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": spacy_model}],
                }
            )
            analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])
        else:
            analyzer = AnalyzerEngine()

        def run_fn(text):
            hits = analyzer.analyze(text=text, language="en")
            if not hits:
                return True, text, []
            # Merge overlapping intervals and replace with [removed]
            intervals = sorted((h.start, h.end) for h in hits)
            merged = []
            for a, b in intervals:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            pieces = []
            last = 0
            for a, b in merged:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), merged

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "hf_ner":
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        threads = int(spec.get("threads", 1))
        torch.set_num_threads(threads)
        model_id = spec["model_id"]
        revision = spec.get("revision")
        hf_kw = {"revision": revision} if revision else {}
        tok = AutoTokenizer.from_pretrained(model_id, use_fast=True, **hf_kw)
        mdl = AutoModelForTokenClassification.from_pretrained(
            model_id, use_safetensors=True, **hf_kw
        ).eval()
        id2label = {int(k): str(v) for k, v in mdl.config.id2label.items()}
        max_len = int(spec.get("max_length", min(getattr(mdl.config, "max_position_embeddings", 512) or 512, 512)))
        stride = int(spec.get("stride", max(64, max_len - 128)))
        o_ids = {i for i, lbl in id2label.items() if lbl.upper() in ("O", "OUTSIDE")}
        cls_id = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
        sep_id = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
        has_special = cls_id is not None and sep_id is not None
        inner_max = max_len - (2 if has_special else 0)

        def run_fn(text):
            if not text.strip():
                return True, text, []
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            offsets = enc["offset_mapping"]
            if not ids:
                return True, text, []
            if len(ids) <= inner_max:
                wins = [(0, len(ids))]
            else:
                wins = [(i, i + inner_max) for i in range(0, len(ids) - inner_max + 1, min(stride, inner_max))]
                if wins[-1][1] != len(ids):
                    wins.append((len(ids) - inner_max, len(ids)))
            # Center-margin stitch predicted label IDs
            pred_ids = [0] * len(ids)
            best_margin = [-1] * len(ids)
            with torch.no_grad():
                for i, j in wins:
                    seq = ([cls_id] + ids[i:j] + [sep_id]) if has_special else ids[i:j]
                    t_ids = torch.tensor([seq], dtype=torch.long)
                    t_mask = torch.ones_like(t_ids)
                    logits = mdl(input_ids=t_ids, attention_mask=t_mask).logits[0]
                    if has_special:
                        logits = logits[1:-1]
                    argmax = logits.argmax(dim=-1).tolist()
                    L = j - i
                    for k in range(L):
                        m = min(k, L - 1 - k)
                        if m > best_margin[i + k]:
                            best_margin[i + k] = m
                            pred_ids[i + k] = argmax[k]
            intervals = []
            for pid, (a, b) in zip(pred_ids, offsets):
                if b > a and pid not in o_ids:
                    if intervals and a <= intervals[-1][1]:
                        intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
                    else:
                        intervals.append((a, b))
            if not intervals:
                return True, text, []
            pieces = []
            last = 0
            for a, b in intervals:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), intervals

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "onnx_hf_ner":
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(spec["model_dir"])
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        onnx_file = model_dir / spec.get("onnx_file", "model.onnx")
        tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(spec.get("threads", 1))
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"])
        input_names = {inp.name for inp in sess.get_inputs()}
        out_name = sess.get_outputs()[0].name
        id2label = {int(k): str(v) for k, v in cfg.get("id2label", {}).items()}
        o_ids = {i for i, lbl in id2label.items() if lbl.upper() in ("O", "OUTSIDE")}
        max_len = int(spec.get("max_length", min(int(cfg.get("max_position_embeddings", 512) or 512), 512)))
        stride = int(spec.get("stride", max(64, max_len - 128)))
        cls_id = tok.token_to_id("[CLS]")
        if cls_id is None:
            cls_id = tok.token_to_id("<s>")
        sep_id = tok.token_to_id("[SEP]")
        if sep_id is None:
            sep_id = tok.token_to_id("</s>")
        has_special = cls_id is not None and sep_id is not None
        inner_max = max_len - (2 if has_special else 0)

        def run_fn(text):
            if not text.strip():
                return True, text, []
            enc = tok.encode(text, add_special_tokens=False)
            ids = enc.ids
            offsets = enc.offsets
            if not ids:
                return True, text, []
            if len(ids) <= inner_max:
                wins = [(0, len(ids))]
            else:
                wins = [(i, i + inner_max) for i in range(0, len(ids) - inner_max + 1, min(stride, inner_max))]
                if wins[-1][1] != len(ids):
                    wins.append((len(ids) - inner_max, len(ids)))
            pred_ids = [0] * len(ids)
            best_margin = [-1] * len(ids)
            for i, j in wins:
                seq = ([cls_id] + ids[i:j] + [sep_id]) if has_special else ids[i:j]
                t_ids = np.asarray([seq], dtype=np.int64)
                feed = {"input_ids": t_ids}
                if "attention_mask" in input_names:
                    feed["attention_mask"] = np.ones_like(t_ids)
                if "token_type_ids" in input_names:
                    feed["token_type_ids"] = np.zeros_like(t_ids)
                logits = sess.run([out_name], feed)[0][0]
                if has_special:
                    logits = logits[1:-1]
                argmax = np.argmax(logits, axis=-1).tolist()
                L = j - i
                for k in range(L):
                    m = min(k, L - 1 - k)
                    if m > best_margin[i + k]:
                        best_margin[i + k] = m
                        pred_ids[i + k] = argmax[k]
            intervals = []
            for pid, (a, b) in zip(pred_ids, offsets):
                if b > a and pid not in o_ids:
                    if intervals and a <= intervals[-1][1]:
                        intervals[-1] = (intervals[-1][0], max(intervals[-1][1], b))
                    else:
                        intervals.append((a, b))
            if not intervals:
                return True, text, []
            pieces = []
            last = 0
            for a, b in intervals:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), intervals

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "openai_privacy_filter":
        import torch
        from transformers import pipeline

        torch.set_num_threads(int(spec.get("threads", 1)))
        model_id = spec.get("model_id", "openai/privacy-filter")
        revision = spec.get("revision")
        pipe_kw = {"revision": revision} if revision else {}
        clf = pipeline(
            task="token-classification",
            model=model_id,
            aggregation_strategy="simple",
            device=-1,
            **pipe_kw,
        )

        def run_fn(text):
            if not text.strip():
                return True, text, []
            hits = clf(text)
            intervals = sorted(
                (int(h["start"]), int(h["end"]))
                for h in hits
                if int(h.get("end", 0)) > int(h.get("start", 0))
            )
            merged = []
            for a, b in intervals:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            if not merged:
                return True, text, []
            pieces = []
            last = 0
            for a, b in merged:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), merged

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "dare":
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        torch.set_num_threads(int(spec.get("threads", 1)))
        model_id = spec.get("model_id", "DataAnonymiser/DARE")
        revision = spec.get("revision")
        hf_kw = {"revision": revision} if revision else {}
        tau = float(spec.get("threshold", 0.175))
        window = int(spec.get("max_length", 512))
        stride = int(spec.get("stride", 64))
        tok = AutoTokenizer.from_pretrained(model_id, **hf_kw)
        mdl = AutoModelForTokenClassification.from_pretrained(model_id, **hf_kw).eval()
        o_id = mdl.config.label2id["O"]

        def _is_ascii_alnum(ch: str) -> bool:
            return ch.isascii() and ch.isalnum()

        def run_fn(text):
            if not text.strip():
                return True, text, []
            enc = tok(
                text,
                max_length=window,
                stride=stride,
                truncation=True,
                padding=True,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            enc.pop("overflow_to_sample_mapping", None)
            with torch.no_grad():
                probs = mdl(**enc).logits.softmax(-1)
            labels = {}
            for w in range(probs.shape[0]):
                for (s, e), p, keep in zip(offsets[w].tolist(), probs[w], enc["attention_mask"][w].tolist()):
                    if not keep or s == e or labels.get((s, e), "O") != "O":
                        continue
                    q = p.clone()
                    q[o_id] = 0
                    labels[(s, e)] = mdl.config.id2label[int(q.argmax())] if float(1 - p[o_id]) >= tau else "O"
            spans = []
            cur = None
            for s, e in sorted(labels):
                lab = labels[(s, e)]
                if lab == "O":
                    cur = None
                    continue
                prefix, typ = lab.split("-", 1)
                if prefix == "B" or cur is None or cur["type"] != typ:
                    cur = {"type": typ, "start": s, "end": e}
                    spans.append(cur)
                else:
                    cur["end"] = e
            intervals = []
            for sp in spans:
                s, e = sp["start"], sp["end"]
                while s < e and text[s].isspace():
                    s += 1
                while e > s and text[e - 1].isspace():
                    e -= 1
                while 0 < s < e and _is_ascii_alnum(text[s]) and _is_ascii_alnum(text[s - 1]):
                    s -= 1
                while s < e < len(text) and _is_ascii_alnum(text[e - 1]) and _is_ascii_alnum(text[e]):
                    e += 1
                if s < e:
                    intervals.append((s, e))
            intervals.sort()
            merged = []
            for a, b in intervals:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            if not merged:
                return True, text, []
            pieces = []
            last = 0
            for a, b in merged:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), merged

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "gliner":
        import torch
        from gliner import GLiNER

        torch.set_num_threads(int(spec.get("threads", 1)))
        model_id = spec["model_id"]
        revision = spec.get("revision")
        kw = {"revision": revision} if revision else {}
        mdl = GLiNER.from_pretrained(model_id, **kw)
        mdl.eval()
        labels = list(spec.get("labels") or ["person", "address", "organization", "phone number", "email"])
        threshold = float(spec.get("threshold", 0.4))

        def run_fn(text):
            if not text.strip():
                return True, text, []
            ents = mdl.predict_entities(text, labels, threshold=threshold)
            intervals = sorted(
                (int(e["start"]), int(e["end"]))
                for e in ents
                if int(e.get("end", 0)) > int(e.get("start", 0))
            )
            merged = []
            for a, b in intervals:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            if not merged:
                return True, text, []
            pieces = []
            last = 0
            for a, b in merged:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), merged

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "gliner2":
        import torch
        try:
            from gliner2 import GLiNER2
        except ImportError as exc:
            raise RuntimeError("Install gliner2 (`pip install gliner2`) to run kind='gliner2'.") from exc

        torch.set_num_threads(int(spec.get("threads", 1)))
        model_id = spec.get("model_id", "fastino/gliner2-privacy-filter-PII-multi")
        revision = spec.get("revision")
        kw = {"revision": revision} if revision else {}
        mdl = GLiNER2.from_pretrained(model_id, **kw)
        labels = list(spec.get("labels") or ["person", "email", "phone number", "address", "organization"])
        threshold = float(spec.get("threshold", 0.4))

        def run_fn(text):
            if not text.strip():
                return True, text, []
            res = mdl.extract_entities(text, labels, threshold=threshold, include_spans=True)
            intervals = []
            ent_map = res.get("entities", res) if isinstance(res, dict) else {}
            if isinstance(ent_map, dict):
                for vals in ent_map.values():
                    for item in vals:
                        if isinstance(item, dict) and "start" in item and "end" in item:
                            a, b = int(item["start"]), int(item["end"])
                            if b > a:
                                intervals.append((a, b))
                        elif isinstance(item, str) and item:
                            pos = text.find(item)
                            while pos != -1:
                                intervals.append((pos, pos + len(item)))
                                pos = text.find(item, pos + len(item))
            intervals.sort()
            merged = []
            for a, b in intervals:
                if merged and a <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], b))
                else:
                    merged.append((a, b))
            if not merged:
                return True, text, []
            pieces = []
            last = 0
            for a, b in merged:
                pieces.append(text[last:a])
                pieces.append("[removed]")
                last = b
            pieces.append(text[last:])
            return True, "".join(pieces), merged

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    elif kind == "agnost_pii":
        try:
            from agnost_pii import Redactor
        except ImportError as exc:
            raise RuntimeError(
                "Install the official package (`pip install agnost-pii`) to run kind='agnost_pii', "
                "or evaluate raw AgnostAI/agnost-pii weights via kind='hf_ner' / kind='onnx_hf_ner'."
            ) from exc

        redactor = Redactor()

        def run_fn(text):
            if not text.strip():
                return True, text, []
            masked, spans = redactor.redact(text)
            intervals = sorted((int(a), int(b)) for a, b, _ in spans if int(b) > int(a))
            return True, masked, intervals

        run_fn("Hello Alice Tan, email alice@example.invalid.")
    else:
        raise ValueError(f"Unknown system kind: {kind}")

    load_ms = (time.process_time_ns() - t0) / 1e6
    limit = spec.get("limit")
    selected = set(spec.get("panels") or [])
    panels = {}
    for key, fname in PANEL_FILES:
        if selected and key not in selected:
            continue
        fpath = panel_dir / fname
        if not fpath.exists():
            continue
        recs = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        if limit:
            recs = recs[: int(limit)]
        panels[key] = _score_panel(recs, run_fn)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    pii_keys = [k for k, v in panels.items() if v["total_spans"] > 0]
    clean_keys = [k for k, v in panels.items() if v["total_spans"] == 0]
    macro = {
        "pii_span_cov_rel": round(sum(panels[k]["span_coverage_released"] for k in pii_keys) / len(pii_keys), 4) if pii_keys else None,
        "pii_crit_cov_all": round(sum(panels[k]["critical_coverage_all"] for k in pii_keys if panels[k]["critical_coverage_all"] is not None) / max(1, sum(1 for k in pii_keys if panels[k]["critical_coverage_all"] is not None)), 4) if pii_keys else None,
        "clean_unchanged": round(sum(panels[k]["clean_unchanged_rate"] for k in clean_keys) / len(clean_keys), 4) if clean_keys else None,
        "clean_fp_char": round(sum(panels[k]["fp_char_rate"] for k in clean_keys) / len(clean_keys), 4) if clean_keys else None,
    }
    return {
        "name": spec["name"],
        "load_cpu_ms": round(load_ms, 1),
        "peak_rss_mb": round(rss_mb, 1),
        "macro": macro,
        "panels": panels,
    }


def run_sweep(specs: list[dict], panel_dir: Path, out_json: Path, panels_filter: list[str] | None = None):
    results = []
    for spec in specs:
        run_spec = dict(spec)
        if panels_filter and "panels" not in run_spec:
            run_spec["panels"] = panels_filter
        print(f"Running {run_spec['name']} in isolated subprocess...", flush=True)
        cmd = [
            sys.executable,
            "-B",
            __file__,
            "--worker",
            json.dumps(run_spec),
            "--panel-dir",
            str(panel_dir),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        row = json.loads(p.stdout)
        results.append(row)
        ps = row["panels"]
        parts = [f"RSS={row['peak_rss_mb']:6.1f}MB load={row['load_cpu_ms']:7.1f}ms"]
        for k in ("panel_a", "panel_b", "panel_d", "panel_e", "panel_f"):
            if k in ps:
                parts.append(f"{k[-1].upper()}={ps[k]['span_coverage_released']:.3f}({ps[k]['cpu_p50_ms']:.1f}ms)")
        for k in ("panel_c", "panel_g"):
            if k in ps:
                parts.append(f"{k[-1].upper()}cln={ps[k]['clean_unchanged_rate']:.3f}")
        print("  " + " | ".join(parts), flush=True)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {out_json}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-panels", action="store_true")
    p.add_argument("--panel-dir", default="local/eval/panels")
    p.add_argument("--panels", help="Comma-separated panel keys (e.g. panel_a,panel_b,...)")
    p.add_argument("--worker", help=argparse.SUPPRESS)
    p.add_argument("--specs", help="JSON file listing systems to evaluate")
    p.add_argument("--out", default="local/eval/results.json")
    args = p.parse_args(argv)

    panel_dir = Path(args.panel_dir)
    if args.worker:
        res = _worker(json.loads(args.worker), panel_dir)
        print(json.dumps(res))
        return
    if args.build_panels:
        build_panels(panel_dir)
    if args.specs:
        specs = json.loads(Path(args.specs).read_text(encoding="utf-8"))
        pf = [x.strip() for x in args.panels.split(",") if x.strip()] if args.panels else None
        run_sweep(specs, panel_dir, Path(args.out), panels_filter=pf)


if __name__ == "__main__":
    main()
