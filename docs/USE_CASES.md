# Use Cases & Copy-Paste Recipes

Pick your scenario below, copy the snippet, and you're running locally on CPU in under two minutes — zero GPU, zero PyTorch required for our ONNX INT8 models (`nano`, `mini`, `base`, `pro`).

## Quick Recommendation Matrix

| What You Are Building | Recommended Model (`model=...`) | Param Scale / Size | Primary API / Binary |
|---|---|---|---|
| **Customer support or internal RAG chatbot** | **`base`** *(default)* | `16.9M` / `59.6 MB` | `LLMGuard` + `stream_restore()` |
| **FastAPI / Starlette production API** | **`base`** *(default)* | `16.9M` / `59.6 MB` | `PrivacyASGIMiddleware` |
| **AI agents, tool calls & MCP workflows** | **`pro`** *(or `base`)* | `32.1M` / `102.2 MB` | `protect_dict()` + optional `ActionBudgetGate` |
| **High-volume logs, metrics & event firehose** | **`nano`** | `3.5M` / `4.2 MB` | `privacy-engine-rs` CLI (`1,078 docs/s` on 4c) |
| **Edge devices, laptops & small containers** | **`mini`** | `13.5M` / `14.3 MB` | `PrivacyEngine(model="mini")` (`132 MB` Rust RAM) |
| **Go, Node.js, TypeScript, Java microservices** | **`base`** *(or `pro`)* | `16.9M` / `59.6 MB` | `privacy-engine-server` HTTP sidecar |
| **Structured IDs/emails only (zero deps)** | **`rules`** | `0` / `0 MB` | `PrivacyEngine()` *(no extra packages)* |

> *Model hosting:* Model weights live publicly on Hugging Face under `TheBoringDept` (not in Git history; zero token needed). For offline or air-gapped hosts, fetch once via `download_model("base")`, copy the directory over, set `PRIVACY_ENGINE_OFFLINE=1`, and pass `PrivacyEngine(model="/path/to/base")`. Run `python3 -m privacy_engine verify` for a zero-API-key loopback leak demo, and see [`COVERAGE_AND_LIMITS.md`](COVERAGE_AND_LIMITS.md) for the exact entity/surface register. Legacy names (`base-ettin-17m-v3-i8`, `base-electra-v3-i8`, `base-ettin-32m-v2-i8`, `nano-v4-i8`) still work as aliases in [`hub.py`](../src/privacy_engine/hub.py).

---

## 1. Customer Support / Internal RAG Chatbot

**Goal:** Mask user names, emails, addresses, cards, and IDs before calling an external LLM, then restore safe placeholders smoothly as tokens stream back.

```python
from privacy_engine import LLMGuard

with LLMGuard(model="base") as guard:
    protected = guard.protect_messages([
        {"role": "system", "content": "You are a concise support assistant."},
        {
            "role": "user",
            "content": "Hi, I'm Alice Tan (alice@example.invalid). My refund for card 4111-1111-1111-1111 is delayed.",
        },
    ])

    # Send `protected.messages` to OpenAI / Anthropic / Gemini / local LLM.
    # High-risk cards are permanently removed; reversible items use random [[pe:...]] tokens.
    receipt = protected.receipts[-1]

    # Non-streaming reply:
    llm_reply = f"Sorry for the wait — I checked {protected.messages[1]['content']}"
    print(guard.restore_text(llm_reply, receipt=receipt))

    # Streaming reply (handles split tokens like "[[pe:per" + "son:a1b2]]" safely):
    def fake_stream():
        for chunk in ["Working ", "on ", "your ", "ticket."]:
            yield chunk

    for safe_chunk in guard.stream_restore(fake_stream(), receipt=receipt):
        print(safe_chunk, end="", flush=True)
```

---

## 2. FastAPI / Starlette Production API

**Goal:** Mask incoming JSON request bodies **before** request loggers, Sentry, or APM tracing layers ever read them.

```python
from fastapi import FastAPI, Request
from privacy_engine import PrivacyASGIMiddleware, PrivacyEngine

engine = PrivacyEngine(model="base")
app = FastAPI()

# In Starlette / FastAPI, the middleware added LAST runs FIRST.
# app.add_middleware(RequestLoggingMiddleware)  # sees masked JSON bodies
app.add_middleware(
    PrivacyASGIMiddleware,
    engine=engine,
    paths=["/api/chat", "/api/support"],  # omit paths to cover all POST/PUT/PATCH JSON routes
)

@app.post("/api/chat")
async def chat(request: Request):
    # request.state.privacy holds the Protected object + RAM restore session.
    # NEVER log, serialize, return, or cache request.state.privacy.
    body = await request.json()
    protected = request.state.privacy
    return {"masked_seen_by_route": body, "allowed": protected.allowed}
```

**Production checklist:**
- Disable body capture in external SDKs (e.g., Sentry: `max_request_body_size="never"`).
- Keep user text out of URL query strings, HTTP headers, cookies, and WebSocket frames (the middleware only inspects `application/json` bodies on `POST`, `PUT`, and `PATCH`).
- See [`../README.md#where-to-place-the-engine`](../README.md#where-to-place-the-engine) for the full placement diagram.

---

## 3. AI Agents, Tool Calls & Multi-Step MCP Pipelines

**Goal:** Scrub structured JSON tool payloads AND stop slow cross-session re-identification when multiple endpoints feed the same downstream data warehouse.

```python
from privacy_engine import PrivacyEngine
from privacy_engine.disclosure import ActionBudgetGate, ActionBudgetPolicy, Journal

engine = PrivacyEngine(model="pro")  # 32.1M — highest recall across all 5 PII panels

# 1. Scrub nested dicts/JSON tool payloads before calling tools or logging traces
payload = {
    "customer": "Alice Tan",
    "email": "alice@example.invalid",
    "note": "Escalated by Bob Lee at Meridian Holdings.",
}
safe_payload = engine.protect_dict(payload)
print(safe_payload.require())
safe_payload.session.close()

# 2. Optional Layer 2: stop cumulative leaks across separate calls sharing an audience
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

For full tool-use and strict JSON schema examples, see [`../examples/rag_and_tools.py`](../examples/rag_and_tools.py) and [`../examples/agent_budget.py`](../examples/agent_budget.py).

---

## 4. High-Volume Logs, Analytics & Telemetry Firehose

**Goal:** Scrub thousands of short log lines or events per second on ordinary CPU cores with under `100 MB` of RAM.

```sh
# Option A: Standalone stripped Rust CLI (fastest — 1,078 docs/s on 4 CPU cores with nano)
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
printf '%s\n' 'User alice@example.invalid charged card 4111-1111-1111-1111' \
  | privacy-engine-rs --mode onnx --model /path/to/cache/nano

# Option B: Tuned 3-stage Cascade (nano first, escalating only uncertain lines to base)
printf '%s\n' 'Contact Alice Tan at Acme Corp via alice@example.invalid' \
  | privacy-engine-rs --mode cascade \
      --nano /path/to/cache/nano \
      --transformer /path/to/cache/base \
      --merge-mode replace --conf-cut 0.78 --risk-cut 0.80 --cap-run 3
```

Prefer pure Python? Use `engine = PrivacyEngine(model="nano")` with `engine.protect_batch(lines, max_workers=4)`.

---

## 5. Edge Devices, Desktop Apps & Tight Containers

**Goal:** Small download (`14.3 MB`), tiny RAM footprint (`132 MB` Rust CLI / `187 MB` Python), and **top clean-text preservation (`97.3%` Panel H, `100%` Panel C, `82.1%` Panel G)**.

```python
from privacy_engine import PrivacyEngine

engine = PrivacyEngine(model="mini")  # 13.5M params, 14.3 MB download, Apache-2.0
res = engine.protect("See Python 3.12 release notes; contact Alice Tan at alice@example.invalid.")
if res.allowed:
    print(res.require())
    res.session.close()
```

Need country-specific IDs (US SSN/ITIN, UK NINO/NHS, EU IBAN/VAT, Singapore NRIC/FIN/UEN)? Pass `Policy.preset("llm", regions=("us", "uk", "eu", "sg"))` — see [`../examples/regional_packs.py`](../examples/regional_packs.py).

---

## 6. Non-Python Services (Go, Node.js, TypeScript, Java)

**Goal:** Run the standalone `6.4 MB` Rust HTTP sidecar (`privacy-engine-server`) beside any language stack with automatic idle session expiry (`--session-ttl-secs 900`) and instant deletion (`DELETE /v1/sessions/{session_id}`).

```sh
# Start sidecar (default idle expiry: 900s / 15 min; pass 0 to disable)
export ORT_DYLIB_PATH=/path/to/libonnxruntime.so
privacy-engine-server \
  --bind 127.0.0.1:8080 \
  --mode onnx \
  --model /path/to/cache/base \
  --session-ttl-secs 900

# 1. Mask user text and attach a session_id
curl -s http://127.0.0.1:8080/v1/protect \
  -H 'Content-Type: application/json' \
  -d '{"text":"Email Alice Tan at alice@example.invalid.","session_id":"chat-42"}'

# 2. Restore LLM reply (supports single `text` or streaming `chunks`)
curl -s http://127.0.0.1:8080/v1/restore \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"chat-42","text":"I drafted a note to [[pe:person:1]]."}'

# 3. Clear original values immediately when the request or chat finishes
curl -s -X DELETE http://127.0.0.1:8080/v1/sessions/chat-42
```

See [`../rust/README.md`](../rust/README.md) for `Dockerfile.sidecar` and all HTTP endpoints (`/health`, `/v1/protect`, `/v1/protect/batch`, `/v1/messages/protect`, `/v1/restore`, `DELETE /v1/sessions/{session_id}`, `/v1/budget/execute`).

---

## Documents, PDFs, Screenshots & Audio

Privacy Engine scans **English text strings, JSON, chat arrays, and tables** — it does not parse binaries directly. Pair it with a local extractor first:

1. **PDFs / Word / HTML:** extract text with `pypdf`, `pymupdf`, `python-docx`, or your Markdown converter → pass text into `engine.protect(text)`.
2. **Scans / screenshots / images:** run local OCR (e.g., Tesseract, PaddleOCR, or Apple Vision) → pass extracted text into `engine.protect(text)`.
3. **Calls / voice notes:** transcribe locally (e.g., Whisper) → pass transcript into `engine.protect(text)`.

> **Honest note:** Always spot-check on sample documents from your own domain before automating outbound sends. Privacy Engine reduces exposure substantially on tested English distributions, but is **not** a legal compliance certificate (GDPR/HIPAA/SOC 2/PDPA) or a 100% recall guarantee.
