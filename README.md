# Privacy Engine

**Apache-2.0 · Python 3.11+ · Zero required dependencies · CPU-first · Optional Rust CLI & Sidecar**

A fast, fail-closed local privacy filter for AI / LLM apps and automation pipelines.
Run it on ordinary CPU hardware to **detect and mask sensitive data locally before
sending text to an LLM or external API**, restore safe replies as they stream back,
and optionally stop slow re-identification across multiple API calls.

![How Privacy Engine Protects Your AI App](docs/assets/architecture.svg)

> **Release status (`0.3.0a1` pre-release).** Built-in rules work out of the box with
> zero extra packages. For unrestricted English prose containing uncued people's names
> and company names, attach one of our small local **ONNX INT8** models (`4.2–102.2 MB`,
> zero PyTorch needed at runtime), run the optional Rust CPU core (`rust/`), or plug
> in Hugging Face, GLiNER, or Microsoft Presidio.
>
> *Model hosting:* The 4 `INT8` models and frozen 8-panel evaluation dataset are
> hosted publicly under **`TheBoringDept`** on Hugging Face (zero token required;
> SHA-256 verified automatically by [`hub.py`](src/privacy_engine/hub.py)).

---

## How It Works in 30 Seconds

1. **You pass user text, chat messages, JSON, or RAG chunks** into `PrivacyEngine` or `LLMGuard`.
2. **Exact rules + a tiny CPU AI model** mask emails, cards, passwords, government IDs,
   names, organisations, and addresses locally in **2–25 ms on a single CPU core**.
3. **Random per-chat placeholders** (`[[pe:person:a1b2]]`) replace reversible items
   while keeping real values in a local RAM-only vault.
4. **A fail-closed double-check** re-scans the masked result and blocks sending if
   deterministic residual checks catch missed or echoed PII — and never silently falls
   back to rules if a requested AI model is missing or fails SHA-256 verification.
5. **Streaming-safe restore** swaps placeholders back to real values as the LLM replies
   (and re-masks any new sensitive text the LLM emits).

Read the full jargon-free walkthrough in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**
and exact entity/surface scope in **[docs/COVERAGE_AND_LIMITS.md](docs/COVERAGE_AND_LIMITS.md)**.

### How the Components Fit Together

![How Privacy Engine Components Fit Together](docs/assets/components_architecture.svg)

---

## How It Compares (Real CPU Benchmarks · 2,585 Held-Out Docs)

Every system below was evaluated on the **exact same 8 held-out English test sets
(`Panels A–H`, `2,585` docs, `9,677` gold spans)**, each running in its own fresh
isolated process.

![CPU Speed vs. Overall PII Caught](docs/assets/pareto_speed_vs_accuracy.svg)

![Leaving Safe Documents Untouched (Panel H)](docs/assets/clean_text_preservation.svg)

### Head-to-Head Summary (19 Systems · Plain-English Metrics)

- **PII Caught (`mSpan`):** Equal-weight average across the 5 PII panels (`A, B, D, E, F`, `1,990` docs) of **released-document** span coverage (withheld docs excluded from the denominator so blocking everything cannot inflate recall). Higher is better.
- **OOD (`B/D/E/F`):** Strictly out-of-distribution 4-panel average **excluding Panel A** (no training-source overlap with OpenPII/Nemotron). Higher is better.
- **High-Risk Secrets (`mCrit`):** Equal-weight average across the 5 PII panels of **all-document** coverage on critical categories (credit cards, passports, national/tax/employee IDs, bank accounts, passwords/credentials). Higher is better.
- **Safe Docs Untouched (`C` / `G` / `H`):** Share of zero-PII documents passing through 100% unchanged (`C`: tricky safe labels, `G`: real everyday prose, `H`: unseen IETF RFCs, Flask, scikit-learn & Python docs). Higher is better.

| System (Exact Model / Repo) | License | Runtime | Peak RAM | **PII Caught** | **OOD (B/D/E/F)** | **High-Risk** | **C / G / H Safe** | Speed (`p50`) |
|---|---|---|---:|---:|---:|---:|---|---:|
| [`DataAnonymiser DARE`](https://huggingface.co/DataAnonymiser/DARE) *(308M · gated)*† | CC BY-NC 4.0 | PyTorch CPU (4t) | 1,738.8 MiB | **98.3%** | — | **99.6%** | 47.5% / 44.2% / 92.0% | 98.0 ms |
| **`Privacy Engine pro`** *(Ours · 32.1M · 102 MB)* | MIT + Apache-2.0 | Rust CLI / ONNX INT8 | 303.7 MB | **96.7%** | **96.5%** | **99.2%** | 99.5% / 76.8% / 96.7% | 24.6 ms |
| **`Privacy Engine mini`** *(Ours · 13.5M · 14 MB)* | Apache-2.0 | Rust CLI / ONNX INT8 | **131.9 MB** | 96.2% | **95.8%** | 97.6% | **100%** / 82.1% / 97.3% | 16.2 ms |
| **`Privacy Engine base`** *(Ours · 16.9M · Default)* | MIT + Apache-2.0 | Rust CLI / ONNX INT8 | 196.7 MB | 96.0% | **95.4%** | **99.3%** | **100%** / 81.0% / 96.0% | **9.1 ms** |
| [`OpenMed SuperClinical Small 44M`](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1) | Apache-2.0 | PyTorch CPU (1t) | 1,121.5 MB | 94.5% | 94.1% | 97.0% | 31.0% / 47.4% / 90.0% | 184.3 ms |
| [`OpenMed SuperClinical Base 184M`](https://huggingface.co/OpenMed/OpenMed-PII-SuperClinical-Base-184M-v1) | Apache-2.0 | PyTorch CPU (4t) | 1,310.2 MB | 93.4% | 93.0% | 94.7% | 45.0% / 62.1% / 97.0% | 527.2 ms |
| **`Privacy Engine nano`** *(Ours · 3.5M · 4.2 MB)* | Apache-2.0 | Rust CLI / ONNX INT8 | **99.6 MB** | 90.8% | 89.5% | 96.2% | 74.5% / 62.1% / 88.3% | **2.2 ms** |
| [`OpenMed privacy-filter-nemotron-v2`](https://huggingface.co/OpenMed/privacy-filter-nemotron-v2) | Apache-2.0 | PyTorch CPU (4t) | 2,840.3 MB | 90.5% | 89.1% | 97.1% | 86.0% / 49.5% / 82.7% | 1,160.6 ms |
| [`NVIDIA GLiNER-PII`](https://huggingface.co/nvidia/gliner-PII) *(384-tok cap)*† | NVIDIA Open Model | GLiNER CPU (4t) | 4,762.3 MiB | 88.4% | — | 89.0% | 4.0% / 47.4% / 79.7% | 552.0 ms |
| [`Isotonic distilbert_finetuned_ai4privacy_v2`](https://huggingface.co/Isotonic/distilbert_finetuned_ai4privacy_v2) | CC BY-NC 4.0 | PyTorch CPU (1t) | 665.5 MB | 85.4% | 85.2% | 92.6% | 44.0% / 24.2% / 66.7% | 116.4 ms |
| [`Gravitee bert-small-pii-detection`](https://huggingface.co/gravitee-io/bert-small-pii-detection)\* | Apache-2.0 | ONNX INT8 (1t) | 149.9 MB | 84.5% | 86.3% | 82.0% | 50.5% / 76.8% / 94.0% | 29.1 ms |
| [`Rizzo-PII 0.3B`](https://github.com/Rizzo-AI-Academy/rizzo-pii) *(Italian-first)*† | MIT | PyTorch CPU (4t) | 1,500.9 MiB | 79.3% | — | 78.6% | 94.0% / 66.3% / 96.0% | 97.2 ms |
| [`OpenAI Privacy Filter`](https://huggingface.co/openai/privacy-filter) *(1.5B MoE · no-org)*†‡ | Apache-2.0 | PyTorch CPU (4t) | 3,691.5 MiB | 76.1% | — | 85.2% | 98.5% / 75.8% / 99.7% | 902.8 ms |
| [`Microsoft Presidio`](https://github.com/microsoft/presidio) (`en_core_web_lg`) | MIT | spaCy (1t) | 1,058.4 MB | 76.0% | 77.7% | 70.5% | 9.5% / 25.3% / 47.0% | 18.5 ms |
| [`Agnost PII`](https://huggingface.co/AgnostAI/agnost-pii) *(32M · `agnost-pii` 0.5.2)*† | MIT | PyTorch CPU (1t) | 738.7 MiB | 75.4% | — | 92.0% | **100%** / **91.6%** / **100%** | 11.0 ms |
| [`Fastino GLiNER2`](https://huggingface.co/fastino/gliner2-privacy-filter-PII-multi)† | Apache-2.0 | GLiNER2 CPU (4t) | 4,448.7 MiB | 75.1% | — | 72.0% | 37.0% / 60.0% / 64.7% | 241.5 ms |
| `Privacy Engine Rules` *(Ours · zero-dep)* | Apache-2.0 | Pure Python | **33.0 MB** | 63.7% | 65.0% | 81.2% | 91.0% / 62.1% / 87.3% | 3.6 ms |
| [`Piiranha v1`](https://huggingface.co/iiiorg/piiranha-v1-detect-personal-information) *(17-type schema)* | CC BY-NC-ND 4.0 | PyTorch CPU (4t) | 1,645.7 MB | 58.7% | 59.5% | 49.2% | 78.5% / 74.7% / 94.0% | 562.2 ms |
| [`LLMFusion GLiNER Sidecar`](https://github.com/moez89/llmfusion-enterprise-ai-harness) *(5-label · 384-tok)*† | Apache-2.0 | GLiNER CPU (1t) | 3,559.1 MiB | 54.2% | — | 9.6% | 8.5% / 57.9% / 57.3% | 146.3 ms |

- **`†`** Measured on Apple M3 Max CPU (macOS 26.6.2, Python 3.12.3, commit `783c2b6`, dataset `TheBoringDept/privacy-engine-eval-v0.3@c04e1535`, macOS bytes→MiB corrected). The M3 Max summary recorded the 5-panel `mSpan` without individual `B/D/E/F` sub-splits, shown as `—` under `OOD (B/D/E/F)`. All other rows ran on Linux Xeon 8581C CPU. Accuracy (`mSpan`/`OOD`/`mCrit`/`C`/`G`/`H`) is hardware-independent.
- **`‡`** **OpenAI Privacy Filter schema note:** `openai/privacy-filter` predicts **8 fixed categories** and does **not** cover `organisation` (`25.7%` of Panel B and `11.9%` of Panel D gold spans). The M3 Max harness also used Transformers `simple` aggregation rather than OpenAI's constrained Viterbi decoder. That accounts for part of its `76.1%` score here (independent 32-benchmark evaluation, [`arXiv:2608.02616`](https://arxiv.org/abs/2608.02616), similarly reports OOD drops on narrative prose, while running at `3.69 GiB` RAM / `903 ms` CPU).
- **`*`** `gravitee-io/bert-small-pii-detection` includes Panel B's upstream `gretelai/synthetic_pii_finance_multilingual` corpus in its published training mix; we explicitly excluded it from ours.
- **`nvidia-gliner-pii`** and **`llmfusion-gliner-multi-pii-v1`** logged truncation at their 384-token limit while scored on full document annotations; **`llmfusion`** evaluates its `urchade/gliner_multi_pii-v1` 5-label sidecar only (not its GCC regex gateway).

### Honest Key Takeaways

- **Leads our 8-panel English CPU benchmark (and strictly OOD Panels `B, D, E, F` + `H`) among commercially licensed systems:** `pro` (`96.7%` mSpan / `96.5%` OOD4 / `99.2%` high-risk), `mini` (`96.2%` / `95.8%` OOD4 / `132 MB` RAM), and `base` (`96.0%` / `95.4%` OOD4 / `99.3%` high-risk / `9.1 ms`) beat **OpenAI Privacy Filter** (`76.1%`‡, `~12–28×` lower RAM), **NVIDIA GLiNER-PII** (`88.4%`, `~93 pts` higher Panel C clean, `~16–36×` lower RAM), **Microsoft Presidio** (`+18–19 pts` OOD4, `+50 pts` Panel H clean), **OpenMed 44M/184M/Nemotron-v2**, **Fastino GLiNER2**, **Rizzo-PII 0.3B** *(Italian-first)*, and **LLMFusion's GLiNER sidecar**. *(Pending independent reproduction on external suites such as TAB, RedactionBench, and PII-Masking-300k.)*
- **Two honest trade-offs worth knowing:**
  - **`DataAnonymiser/DARE`** leads raw recall (`98.3%` vs `96.7%` `pro`), **but** is gated **`CC BY-NC 4.0` (non-commercial only)**, uses `1.7 GiB` RAM (~`5.7×` `pro`), and over-masks half of Panel C & G clean prose (`47.5%` / `44.2%` vs `99.5%` / `76.8%` for `pro`).
  - **`Agnost PII`** leads clean preservation (`100%` C / `91.6%` G / `100%` H — tuned for agent/OTel traces), **but** catches **`20.6–21.3 pts` less PII** (`75.4%` vs `96.0–96.7%`) and **`7.3 pts` fewer high-risk secrets** (`92.0%` vs `99.3%`) while using `~2.4–5.6×` more RAM.

Full per-panel breakdowns, Python ONNX INT8 numbers, ONNX-exported `OpenMed` 44M/184M/434M results, tuned Rust Cascade, and historical 500-doc control split live in **[benchmarks/RESULTS.md](benchmarks/RESULTS.md)**.

---

## Which Model Should I Pick? (Standardized Tiers)

![Which Privacy Engine Model Should You Pick?](docs/assets/model_picker.svg)

All 4 models live in the **[`Privacy Engine v0.3` Collection](https://huggingface.co/collections/TheBoringDept/privacy-engine-v03-6b36159889ff11dcf81071d4)** under `TheBoringDept` and are pinned in [`src/privacy_engine/hub.py`](src/privacy_engine/hub.py) by immutable commit SHA + SHA-256 checksums:

| Model (`model=...`) | Param Scale & Backbone | License | Download | Peak RAM (Rust) | Speed (`p50`) | PII / High-Risk | Safe (`C / G / H`) | Role | Hugging Face Repo |
|---|---|---|---:|---:|---:|---|---|---|---|
| **`base`** *(default)* | `16.9M` · ModernBERT (cased) | MIT + Apache-2.0 | `59.6 MB` | `197 MB` | `9.1 ms` | `96.0%` / **`99.3%`** | **`100%`** / `81.0%` / `96.0%` | **Recommended default** — ~90% of apps | [`privacy-engine-base`](https://huggingface.co/TheBoringDept/privacy-engine-base) |
| **`mini`** | `13.5M` · ELECTRA-small | Apache-2.0 | **`14.3 MB`** | **`132 MB`** | `16.2 ms` | `96.2%` / `97.6%` | **`100%`** / **`82.1%`** / **`97.3%`** | **Tiny footprint** — edge, laptops, containers | [`privacy-engine-mini`](https://huggingface.co/TheBoringDept/privacy-engine-mini) |
| **`pro`** | `32.1M` · ModernBERT (cased) | MIT + Apache-2.0 | `102.2 MB` | `304 MB` | `24.6 ms` | **`96.7%`** / `99.2%` | `99.5%` / `76.8%` / `96.7%` | **Max recall & safety** — lowest `0.06%` H FP | [`privacy-engine-pro`](https://huggingface.co/TheBoringDept/privacy-engine-pro) |
| **`nano`** | `3.5M` · Custom dilated CNN | Apache-2.0 | **`4.2 MB`** | **`100 MB`** | **`2.2 ms`** | `90.8%` / `96.2%` | `74.5%` / `62.1%` / `88.3%` | **Firehose speed** — `1,078 docs/s` logs (4c) | [`privacy-engine-nano`](https://huggingface.co/TheBoringDept/privacy-engine-nano) |

> **Backwards-compatible aliases:** Former experiment names (`base-ettin-17m-v3-i8`, `base-electra-v3-i8`, `base-ettin-32m-v2-i8`, `nano-v4-i8`) still work automatically via `MODEL_ALIASES` in [`src/privacy_engine/hub.py`](src/privacy_engine/hub.py).
>
> **Where weights live:** Binary `.onnx` weights are intentionally **not** committed in Git history (keeps clones fast and avoids GitHub's 100 MB file limit; `pro` is `102.2 MB`). All four verified weight bundles live on **Hugging Face** in the [`Privacy Engine v0.3` Collection](https://huggingface.co/collections/TheBoringDept/privacy-engine-v03-6b36159889ff11dcf81071d4) and are downloaded + SHA-256 verified automatically by [`src/privacy_engine/hub.py`](src/privacy_engine/hub.py). For offline or air-gapped hosts, fetch a model once (via `download_model("base")` or `huggingface-cli download`), copy the folder over, set `PRIVACY_ENGINE_OFFLINE=1`, and pass `PrivacyEngine(model="/path/to/base")`.
>
> **Why `INT8` instead of `FP32`?** `FP32` is the uncompressed training master; `INT8` is the smaller, faster production copy. Our quantization-aware + selective `INT8` recipe matches or beats `FP32` on unseen PII panels using less disk, RAM, and CPU.

---

## Install

```sh
# Core (pure Python standard library + SQLite, zero dependencies)
pip install -e .

# Recommended: run our local ONNX INT8 models (zero PyTorch required)
pip install -e ".[onnx]"

# Optional extras
pip install -e ".[yaml]"      # YAML policy files (JSON works out of the box)
pip install -e ".[hf]"        # Hugging Face token-classification adapter
pip install -e ".[gliner]"    # GLiNER / GLiNER2 adapter
pip install -e ".[presidio]"  # Microsoft Presidio adapter
pip install -e ".[train]"     # Standalone training, calibration & ONNX export kit
```

---

## 3-Line Quickstart

```python
from privacy_engine import PrivacyEngine

# Zero-dependency rules baseline (structured IDs, emails, cards, credentials)
engine = PrivacyEngine()
result = engine.protect("Email alice@example.com about account 4111-1111-1111-1111.")
print(result.require())
result.session.close()
```

Use a downloaded Hugging Face ONNX INT8 model (public, auto-verified with SHA-256 — zero token needed):

```python
from privacy_engine import PrivacyEngine

engine = PrivacyEngine(model="base")  # or "nano", "mini", "pro"
result = engine.protect("Contact Alice Tan at Acme Corp via alice@example.invalid.")
print(result.require())
result.session.close()
```

Verify wire-level protection in 1 command (zero API key, strictly loopback `127.0.0.1`):

```sh
python3 -m privacy_engine verify               # zero-dep rules baseline
python3 -m privacy_engine verify --model base  # with ONNX INT8 base model
```

### Pick Your Use Case (Copy-Paste Recipes)

| Scenario | Recommended Model | Start Here |
|---|---|---|
| Customer support / internal RAG chatbot | `base` | [`LLMGuard` + streaming restore](docs/USE_CASES.md#1-customer-support--internal-rag-chatbot) |
| FastAPI / Starlette production API | `base` | [`PrivacyASGIMiddleware` + Sentry checklist](docs/USE_CASES.md#2-fastapi--starlette-production-api) |
| AI agents, tool calls & MCP workflows | `pro` *(or `base`)* | [`protect_dict()` + Layer 2 `ActionBudgetGate`](docs/USE_CASES.md#3-ai-agents-tool-calls--multi-step-mcp-pipelines) |
| High-volume logs & telemetry firehose | `nano` | [`privacy-engine-rs` CLI & Cascade](docs/USE_CASES.md#4-high-volume-logs-analytics--telemetry-firehose) |
| Edge devices, laptops & small containers | `mini` | [`14.3 MB` / `132 MB` RAM recipe](docs/USE_CASES.md#5-edge-devices-desktop-apps--tight-containers) |
| Go, Node.js, TypeScript & Java services | `base` | [`privacy-engine-server` HTTP sidecar](docs/USE_CASES.md#6-non-python-services-go-nodejs-typescript-java) |

Full copy-pasteable code for all 6 scenarios (plus PDFs, screenshots, and audio) lives in **[docs/USE_CASES.md](docs/USE_CASES.md)**.

### Safe LLM Chat & Streaming Restore

```python
from privacy_engine import LLMGuard

with LLMGuard(model="base") as guard:
    protected = guard.protect_messages([
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi, my email is alice@example.com and my name is Alice Tan."},
    ])
    # Send `protected.messages` to your LLM provider.
    reply = f"Thanks! I sent the summary to {protected.messages[1]['content'].split()[-1]}"
    print(guard.restore_text(reply, receipt=protected.receipts[-1]))
```

For streaming LLM output, `guard.stream_restore(chunks, receipt=receipt)` buffers split `[[pe:...]]` tokens across chunks, checks issued markers, and re-masks any newly generated sensitive text before emitting output.

For structured JSON payloads or tool calls, use `engine.protect_dict(payload)` (strict typed schemas via `protect_json`, `protect_table`, and `protect_prompt`).

---

## Optional High-Speed Rust CLI, HTTP Sidecar & PyO3 Accelerator (`rust/`)

- **`privacy-engine-rs` CLI** (`3.8 MB` stripped): `1,078 docs/s` (`nano`),
  `279 docs/s` (`base`), `147 docs/s` (`mini`), `108 docs/s` (`pro`) on 4 CPU cores.
- **Tuned 3-stage Cascade** (`nano → base` or `nano → pro`): runs `nano` first
  and escalates only uncertain documents (`58.9%` escalation, down from `91.4%`),
  giving `8.6 ms` Panel A p50 in `replace` mode (`union` opt-in for `99.5%` critical recall).
- **`privacy-engine-server` HTTP Sidecar** (`6.4 MB` stripped, `axum 0.8` + bundled SQLite
  WAL ledger, `Dockerfile.sidecar`, `--session-ttl-secs` + `DELETE /v1/sessions/{session_id}`)
  for Go, Node, Java, or microservice fleets.
- **`_privacy_engine_rs` PyO3 accelerator** (`2.3 MB`, disable anytime with
  `PRIVACY_ENGINE_NO_RUST=1`).

See **[rust/README.md](rust/README.md)** for build, CLI, Docker, and endpoint docs.

---

## Optional Layer 2: Multi-Call Disclosure Budgets (`privacy_engine.disclosure`)

Stop separate sessions, agents, or tools from leaking enough clues to re-identify
someone over time using a crash-safe SQLite journal:

```python
from privacy_engine.disclosure import ActionBudgetGate, ActionBudgetPolicy, Journal

policy = ActionBudgetPolicy({
    "revision": 1,
    "max_calls": 3,
    "max_labels": 2,
    "visibility": "calls",
    "audiences": {
        "crm_api": ["shared_warehouse", "crm_team"],
        "billing_api": ["shared_warehouse", "billing_team"],
    },
    "deny_together": [["bank_details", "home_address"]],
})
journal = Journal.create("budget.sqlite", policy)
gate = ActionBudgetGate(policy, journal)
```

---

## Opt-In Regional Packs & Production Helpers

- **Global English first (`regions=()`):** avoids accidental collisions (such as bare
  8-digit numbers colliding with phone numbers). Enable validated country packs
  explicitly with `regions=["us", "uk", "eu", "sg"]` (SSN/ITIN/ABA, NINO/NHS, IBAN/VAT,
  NRIC/FIN/UEN).
- **Production helpers:** SHA-256 verified `privacy_engine.hub`, batched
  `engine.protect_batch(texts)`, thread-pool offloaded `AsyncPrivacyEngine` /
  `AsyncLLMGuard`, and zero-dep `PrivacyASGIMiddleware` (see
  [`examples/production_async_asgi.py`](examples/production_async_asgi.py)).

---

## Where to place the engine

![Where to Place Privacy Engine in Your Stack](docs/assets/deployment_placement.svg)

The engine only protects what it sees first. Anything that reads a request before
the engine runs (a request logger, Sentry, an APM agent, a tracing layer) sees the
raw text. The engine itself never logs, prints or writes user text to disk.

### 1. Run it before any logging or telemetry

`PrivacyASGIMiddleware` must be the first thing to read the request body. In
Starlette and FastAPI the middleware added **last** runs **first**, so add it after
everything else:

```python
app = FastAPI()
app.add_middleware(RequestLoggingMiddleware)   # sees masked bodies
app.add_middleware(PrivacyASGIMiddleware, engine=engine, paths=["/api/chat"])  # runs first
```

Error trackers and tracing SDKs often capture request bodies on their own, outside
your middleware stack. Turn body capture off in them (for Sentry, set
`max_request_body_size="never"`) or make sure they only read masked data.

### 2. Cover every path that carries user text

The middleware only masks **JSON request bodies** (`application/json`) on the
`paths` you configure, for `POST`, `PUT` and `PATCH` (omitting `paths` covers all
matching HTTP paths; passing `paths=[...]` restricts masking to those prefixes).
The following pass through unchanged:

- requests to paths you did not list (when `paths` is set)
- other content types (form data, multipart uploads, plain text)
- query strings, headers and cookies
- WebSocket messages

List every route that accepts user text. Keep user text out of URLs and headers,
or protect it yourself with `engine.protect()` before it is logged.

### 3. Treat request state as sensitive

After masking, the middleware puts the full `Protected` result at
`scope["state"]["privacy"]` (`request.state.privacy` in FastAPI). It includes the
session that can turn placeholders back into the original values. Do not log,
serialize, return or cache it. The session is cleared when the request finishes.

### 4. Know how long original values live

- **Python:** original values stay in a RAM-only session and are cleared when the
  session closes (at the end of the request with the middleware, or when you call
  `session.close()`).
- **Rust server (`privacy-engine-server`):** each `session_id` vault stays in
  memory with an automatic idle expiry (`--session-ttl-secs`, default **`900`**
  seconds / 15 minutes; pass `0` to disable idle expiry), swept lazily and by a
  background reaper every 60 seconds. Call `DELETE /v1/sessions/{session_id}` as
  soon as a request or chat ends to clear original values immediately.

---

## Datasets, Reproducibility & Documentation

| Guide | What's Inside |
|---|---|
| **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)** | Plain-English architecture, components, streaming restore, ONNX INT8 & model picker |
| **[docs/COVERAGE_AND_LIMITS.md](docs/COVERAGE_AND_LIMITS.md)** | 35-category taxonomy, detector tiers, regional packs, surfaces & known limits |
| **[docs/USE_CASES.md](docs/USE_CASES.md)** | Role recommendations and copy-paste recipes for chatbots, RAG, agents, logs, PDFs & sidecars |
| **[docs/DATASETS_AND_PROVENANCE.md](docs/DATASETS_AND_PROVENANCE.md)** | Every training & eval dataset, commit SHA, license, anti-leakage check & rebuild guide |
| **[benchmarks/RESULTS.md](benchmarks/RESULTS.md)** | Full 8-panel tables (19 live systems), OOD4 column, Rust CLI/Cascade & explicit competitor catalog |
| **[benchmarks/m3max_external_8panel.json](benchmarks/m3max_external_8panel.json)** | Verified Apple M3 Max 8-panel results for OpenAI, NVIDIA, GLiNER2, Agnost, Rizzo-PII, DARE & LLMFusion |
| **[benchmarks/pending_competitors.json](benchmarks/pending_competitors.json)** | Pinned competitor specs used to run the external 7-system 8-panel suite |
| **[benchmarks/dataset_manifest.json](benchmarks/dataset_manifest.json)** | Machine-readable SHA-256 manifest for Panels A–H (`2,585` docs, `9,677` spans) |
| **[DESIGN_PRINCIPLES.md](DESIGN_PRINCIPLES.md)** | Empirical design lessons (cumulative leaks, silence channel, fail-closed checks) |
| **[rust/README.md](rust/README.md)** | Native Rust core, CLI, HTTP sidecar (`DELETE /v1/sessions/{session_id}`), Docker & Criterion wins |
| **[training/README.md](training/README.md)** | Train, calibrate, QAT-quantize, and export your own models (`model_cards/`) |
| **[AGENTS.md](AGENTS.md)** / **[CLAUDE.md](CLAUDE.md)** | Architecture map, security invariants & test commands for coding agents |
| **[llms.txt](llms.txt)** | Compact machine-readable repo index for LLMs and AI tools |
| **[CONTRIBUTING.md](CONTRIBUTING.md)** | Fork/PR workflow, local verification, invariants & Apache-2.0 contribution terms |
| **[SECURITY.md](SECURITY.md)** | Private vulnerability reporting, scope & zero-PII reporting rules |
| **[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)** | Contributor Covenant v2.1 community standards |
| **[CHANGELOG.md](CHANGELOG.md)** | Release notes and notable changes (`0.3.0a1` + `[Unreleased]`) |

Frozen 8-panel evaluation suite on Hugging Face:
**[`TheBoringDept/privacy-engine-eval-v0.3`](https://huggingface.co/datasets/TheBoringDept/privacy-engine-eval-v0.3)**
*(public release; panel JSONL files frozen at `c04e1535f9d7d343b611977d5aee7614442ed8aa`, zero token required).*

---

## Honest Limitations

- **English-only, text-only:** For PDFs, Word files, images, screenshots, or audio,
  run a text extractor / OCR / transcription tool first, then pass the text here.
- **Not a legal compliance certificate:** Passing tests or public benchmarks does not
  constitute GDPR, HIPAA, SOC 2, or PDPA certification, nor a differential-privacy
  guarantee.
- **Always validate on your own data:** Rule-only mode (`model="rules"`) misses uncued
  names in prose (`~64%` PII caught); attach one of the ONNX models above for general
  free-form text, and spot-check on samples from your own domain before production use.

---

## License & Attribution

Source code is licensed under **[Apache-2.0](LICENSE)**. Optional model backbones
carry their upstream licenses (`Apache-2.0` for `mini` / `electra-small` and `nano`,
`MIT` for `base` / `ettin-encoder-17m` and `pro` / `ettin-encoder-32m`). Complete
third-party dataset and encoder attributions live in **[NOTICE](NOTICE)**.
