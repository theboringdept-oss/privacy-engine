# Benchmarks

## 1. Zero-dependency CPU microbenchmark

Run locally with pure standard-library Python 3.11+:

```sh
python -B benchmarks/bench_cpu.py
```

Measures process CPU and elapsed wall time across:
- `rules_64`, `rules_512`, `rules_2048` (text scaling)
- `multi_field_doc` (multi-line business document verifying 0% false Pass-2 egress holds)
- `llm_chat_roundtrip` (`LLMGuard.protect_messages` + `restore_text`)
- `stream_restore` (chunked `StreamRestorer` boundary buffering)
- `action_budget_gate` (durable SQLite `ActionBudgetGate.execute`)

## 2. Unified 8-panel evaluation suite (`eval_suite.py`)

See [RESULTS.md](RESULTS.md) for the measured `0.3.0a1` Phase 5 and Phase 5.5
results across **8 held-out panels (`2,585` docs, Panels A–H)** — including
real unseen technical docs (Panel H: disjoint IETF RFCs, `pallets/flask`,
`scikit-learn`, and Python 3.12 stdlib docs), `OpenMed` 44M / 184M / 434M (ONNX
INT8 and PyTorch FP32), `OpenMed/privacy-filter-nemotron-v2` (2.8 GB), official
Gravitee `model.quant.onnx`, Presidio, `isotonic-distilbert`, and `piiranha-v1`
— plus standalone Rust CLI & tuned 3-stage Cascade results.

```sh
# Build Panels A-G under local/eval/panels/ (2,285 docs) + Panel H (300 docs):
python -B benchmarks/eval_suite.py --build-panels
python -B -m training.fetch_clean_prose

# Export Apache-2.0 HF competitors to ONNX INT8 under local/models/competitors/:
python -B benchmarks/export_competitors_onnx.py --only gravitee
python -B benchmarks/export_competitors_onnx.py --only small   # or base, large

# Evaluate any JSON list of system specs in isolated subprocesses:
python -B benchmarks/eval_suite.py --specs local/eval/p5_b1b_ours.json --out local/eval/p5_b1b_results.json
# Optional subset filter: --panels panel_a,panel_b,panel_c
```

Each system runs in its own fresh subprocess so `load_cpu_ms`, `peak_rss_mb`, and
per-document `cpu_p50_ms` / `cpu_p95_ms` stay uncontaminated; `eval_suite.py`
writes output JSON incrementally after every completed system.

## 3. Custom public PII evaluation harness (`compare_public.py`)

`compare_public.py` accepts any JSONL file of `{"text": ..., "spans": [{"start", "end", "value", "label"}]}`
records (for example sampled from `gretelai/synthetic_pii_finance_multilingual`,
`ai4privacy/pii-masking-openpii-1.5m`, `nvidia/Nemotron-PII`, or
`presidio-evaluator`).

It always reports **released-only exposure**, **all-document exposure**,
**withhold rate**, **masked-outside-gold rate**, **load CPU**, and **per-document
CPU p50/p95** side by side so that high withholding cannot disguise missed
entities.

## Historical baseline context (prior private runs)

Earlier private runs are summarized here purely for architectural context (not
endorsements or universal guarantees):

- **Rules-only vs. Presidio on 1,000 Gretel English finance docs (v0.2.0a2, pre-barrier-fix):**
  The v0.2.0a2 rules baseline used ~5–14× less CPU per doc than Presidio (`en_core_web_lg`)
  and caught more structured credentials/bank/phone patterns, **but** withheld 70.9% of
  documents (due to `unknown_sensitive` + the Pass-2 space-padding egress bug fixed in v0.3.0a1)
  and missed ~53% of person names on released documents.
- **Native ONNX `Tagger` (3.46M & 900K) vs. pretrained transformers (500-doc internal English split):**
  Native `Tagger` achieved high span coverage at 2.5–3.8 ms p50 CPU and ~73–93 MB RAM,
  compared with ~329 ms / ~2.9 GB for OpenMed and ~1,189 ms / ~3.1 GB for GLiNER2.
  However, hash-based `Tagger` features degraded substantially on out-of-distribution text
  and over-masked more clean prose than full pretrained backbones.
