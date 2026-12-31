# How Privacy Engine Works (Plain-English Guide)

No machine-learning jargon required. This guide explains **why** Privacy Engine
exists, **what** happens to your data step by step, **why** there are four model
sizes, and **what** it does not try to do.

![How Privacy Engine Protects Your AI App](assets/architecture.svg)

---

## 1. Why Does This Exist?

When you connect an AI assistant, chatbot, or automation tool to real user data
(support tickets, emails, contracts, logs), you usually hit three frustrations
with existing tools:

1. **Simple find-and-replace rules miss real names and companies.** Regular
   expressions catch well-formatted emails and credit card numbers, but they
   can't tell whether `"Jordan"` is a person or a country, or whether `"Meridian
   Holdings"` is a company or a feature name.
2. **Large AI privacy models are slow, heavy, and over-eager.** Running a
   180M–430M parameter model on a regular CPU server takes 0.2–1.2 seconds per
   message, eats 1–3 GB of RAM, and often masks innocent everyday words like
   `"Apache 2.0"`, `"Account Settings"`, or `"Tuesday Morning"`.
3. **Checking one message at a time misses slow leaks.** Even if every single
   message looks harmless on its own, sending `"Job title"` in call 1, `"Hire
   date"` in call 2, and `"Branch office"` in call 3 to the same partner can
   uniquely identify one person.

Privacy Engine addresses all three on ordinary CPU hardware — with **zero external
network calls** during scanning.

---

## 2. What Happens Step by Step (Layer 1)

Suppose your user types:

> `"Please email Alice Tan at alice@acme.com about card 4111-1111-1111-1111."`

Here is what happens **inside your own server** before anything leaves:

1. **Clean disguised text.** People and copy-pasted PDFs often hide invisible
   characters, split letters with odd accents, or swap letters for look-alike
   Unicode characters. Privacy Engine flattens those safely while remembering
   every character's exact original position.
2. **Run exact rules + a tiny CPU AI model together.**
   - **Exact rules** handle things with strict mathematical patterns (credit
     cards checked with the Luhn checksum, API keys, passwords, emails, SSNs,
     NHS numbers, IBANs, Singapore NRIC/FIN when regional packs are enabled).
     Smart guards stop false alarms on software versions (`Python 3.12.1.0`) and
     software licenses (`MIT license`, `Apache 2.0`).
   - **Tiny CPU AI model (ONNX INT8)** reads the sentence in context to catch
     uncued people's names, company names, street addresses, and subtle personal
     details — in **2 to 25 milliseconds** on a single CPU core.
3. **Replace secrets with random placeholders.** Privacy Engine swaps each
   detected item for a meaningless token specific to *this* conversation:
   > `"Please email [[pe:person:a1b2]] at [[pe:email:c3d4]] about card [REMOVED]."`
   - Reversible items (like names and emails) are stored in a **local-only
     session vault** in RAM.
   - High-risk items (like cards, passwords, and government IDs) are permanently
     removed by default under `Policy.preset("llm")`.
4. **Safety double-check (fail closed).** Before returning text to send to an
   LLM or API, Privacy Engine scans the *masked* result one more time. If
   deterministic residual checks catch a repeated or missed secret, or if a
   requested AI model is missing or fails its SHA-256 tamper check, **sending is
   blocked** rather than silently falling back to raw text.
5. **Live local restore when the answer streams back.** For detected items, the
   external LLM receives placeholders instead of raw values and writes them back
   in its reply:

```mermaid
sequenceDiagram
    participant U as Your User
    participant PE as Privacy Engine (Your CPU)
    participant V as Local Session Vault (RAM)
    participant LLM as External LLM / API

    U->>PE: "Email Alice Tan at alice@acme.com"
    PE->>V: Store a1b2="Alice Tan", c3d4="alice@acme.com"
    PE->>LLM: "Email [[pe:person:a1b2]] at [[pe:email:c3d4]]"
    LLM-->>PE: "Done! I drafted a note to [[pe:person:a1b2]]."
    PE->>V: Look up a1b2 (streaming-safe chunk buffer)
    PE-->>U: "Done! I drafted a note to Alice Tan."
```

Even if the LLM streams half a token (`"[[pe:per"` in chunk 1 and `"son:a1b2]]"`
in chunk 2), `StreamRestorer` waits until the closing `]]` arrives, restores the
real name, and re-masks any brand-new personal data the LLM itself tries to emit.

---

## 3. Stopping Slow Multi-Call Leaks (Optional Layer 2)

Single-message filtering cannot stop someone from piecing together facts sent
across **different** sessions, tools, or endpoints.

Example:
- At 9:00 AM, your agent sends `{"role": "Principal Actuary"}` to `analytics_api`.
- At 2:00 PM, a different chat sends `{"start_month": "2019-03"}` to `reporting_api`.
- Both APIs feed the same underlying data warehouse (`shared_warehouse`).

By turning on `ActionBudgetGate` (or `Gateway` for provenance-bound workflows),
Privacy Engine writes every outbound call to a crash-safe **SQLite ledger** keyed
by the **real underlying audience** (`shared_warehouse`), not just the endpoint
name. Before the second call executes, it checks whether the recipient pool
already hit its call cap or forbidden label combination (`deny_together`), and
blocks the call before any effect happens.

---

## 4. What Does "ONNX INT8 on CPU" Actually Mean?

When researchers train a neural model, weights are stored as full 32-bit decimal
numbers (`FP32`) — think of it like an uncompressed studio master audio file.

- **ONNX** is an open, portable format that runs those models directly using
  fast C++ math on normal CPUs — no heavyweight PyTorch library or GPU needed.
- **INT8** compresses most weights from 32-bit decimals down to 8-bit whole
  numbers — roughly 3–4× smaller on disk, faster on CPU, and much lighter on RAM.
- **Why naive compression breaks other models:** Modern transformer designs
  (like ModernBERT and DeBERTa-v2) have sensitive internal spikes. In our
  benchmarks, blindly applying standard INT8 compression dropped `OpenMed Base
  184M` from `93.4%` down to `59.6%` PII caught, and `OpenMed Large 434M` down
  to `34.1%`!
- **What we did differently:** We used 1 lightweight round of
  quantization-aware training (*teaching the model to stay accurate while
  rounded*) and kept the two most sensitive layers in full precision
  (`dynamic_selective`). That recovered **+31.7 points** over naive static
  compression and actually **beat** our own uncompressed `FP32` master on
  several unseen test sets while running faster with less RAM.

---

## 5. Why Are There Four Model Sizes?

On a CPU, physics gives you a three-way trade-off: **file size/RAM vs. speed vs.
accuracy**. One tiny model cannot be 4 MB, scan 1,000 docs/sec, *and* match a
32M-parameter transformer on subtle company names.

![Which Privacy Engine Model Should You Pick?](assets/model_picker.svg)

- **Start with `base` (`16.9M`, Recommended Default)** if you just want
  one model that handles ~90% of AI apps: **99.3%** high-risk secrets caught
  (Rust CLI; **99.4%** Python), **96.0%** overall PII (Rust CLI), **100%** tricky safe sentences left alone,
  **96.0%** unseen technical docs left alone, and **~9 ms** per doc on Rust.
- **Pick `mini` (`13.5M`)** for tiny containers, edge devices, or laptops
  (`14.3 MB` download, `132 MB` Rust RAM, **97.3%** unseen technical docs left
  alone — beating `OpenMed SuperClinical Base 184M` at 54× higher speed).
- **Pick `pro` (`32.1M`)** when catching every possible company name and
  subtle detail matters more than ~2× extra latency (**96.7%** overall PII,
  lowest false-positive character rate at **0.06%** on Panel H).
- **Pick `nano` (`3.5M`)** for high-volume log/telemetry pipelines (`4.2 MB`,
  `100 MB` RAM, **`1,078 docs/s`** on 4 CPU cores). It is a tiny custom CNN
  rather than a transformer, so expect slightly more over-masking on ordinary
  prose than the three transformer editions.

> **Backwards-compatible aliases & Rust cascade:** Former pre-release names
> (`base-ettin-17m-v3-i8`, `base-electra-v3-i8`, `base-ettin-32m-v2-i8`,
> `nano-v4-i8`) still work as aliases in [`../src/privacy_engine/hub.py`](../src/privacy_engine/hub.py).
> Our standalone Rust CLI (`privacy-engine-rs`) can also run `nano` first and
> only wake up `base` or `pro` on uncertain documents, cutting average latency
> to **8.6 ms** (`replace` merge mode) with only **58.9%** of documents
> escalated (down from 91.4%).

---

## 6. Real-World Scenarios, Placement & Honest Limitations

![Where to Place Privacy Engine in Your Stack](assets/deployment_placement.svg)

Always run Privacy Engine **before** request loggers, error trackers (e.g., Sentry),
or tracing SDKs read raw JSON bodies — it only protects what it sees first. See
[`../README.md#where-to-place-the-engine`](../README.md#where-to-place-the-engine) for
the FastAPI/Starlette middleware ordering snippet and session lifetime details, and
[`USE_CASES.md`](USE_CASES.md) for copy-paste adoption recipes.

**How the pieces connect under the hood:**

![How Privacy Engine Components Fit Together](assets/components_architecture.svg)

**Great fits:**
- Customer-support and internal RAG chatbots calling hosted LLMs
- Masking tool arguments, JSON payloads, and structured tables before logging
- Scrubbing server logs and event streams locally on CPU (`nano` / Rust)
- Protecting multi-step AI agent pipelines from slow cross-session leaks

**What Privacy Engine does NOT do (read before deploying):**
- **Text only, English first.** It scans strings, JSON, chat arrays, and
  tables. For PDFs, Word docs, screenshots, or audio, extract text first (e.g.,
  with a PDF parser, OCR, or speech-to-text tool), then pass that text into
  Privacy Engine.
- **Not a legal certification.** Passing tests and public benchmarks does not
  constitute GDPR, HIPAA, SOC 2, or PDPA compliance certification.
- **Not a mathematical anonymity proof.** Like every NER/redaction filter, it
  reduces exposure dramatically on tested distributions — it does not offer a
  formal differential-privacy guarantee or 100% recall on unseen data.
- **Verify rules on your own domain.** Always run a quick spot-check on sample
  documents from your actual app before turning on automatic outbound sending.

---

For exact benchmark tables and competitor links, see
[`../benchmarks/RESULTS.md`](../benchmarks/RESULTS.md). For full dataset sources,
licenses, hashes, and reproduction commands, see
[`DATASETS_AND_PROVENANCE.md`](DATASETS_AND_PROVENANCE.md).
