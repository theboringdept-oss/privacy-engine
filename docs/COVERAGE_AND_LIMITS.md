# Coverage & Known-Limits Register

Plain-English inventory of what **Privacy Engine (`0.3.0a1`)** detects, what it
does by default, which surfaces it protects automatically, and where it stops.
Always verify on synthetic samples from your own domain before relying on it in
production.

---

## 1. Entity Categories (`35` Sensitive Categories)

Defined in [`src/privacy_engine/taxonomy.py`](../src/privacy_engine/taxonomy.py)
and mapped to actions in [`src/privacy_engine/policy.py`](../src/privacy_engine/policy.py).

| Role | Categories | Default `Policy.preset("llm")` Action | Restored on Reply? |
|---|---|---|---|
| **Identity** | `person`, `organisation`, `username` | **Pseudonymise** (`[[pe:...]]`) | Yes |
| **Identity (high-risk IDs)** | `national_id`, `passport`, `tax_id`, `employee_id`, `registration_id` | **Remove** (`[removed]`) | No |
| **Contact** | `email`, `phone` | **Pseudonymise** (`[[pe:...]]`) | Yes |
| **Contact (location)** | `address`, `location`, `postal_code` | **Remove** (`[removed]`) | No |
| **Account** | `account_reference` | **Pseudonymise** (`[[pe:...]]`) | Yes |
| **Account (financial)** | `bank_account`, `credit_card` | **Remove** (`[removed]`) | No |
| **Access / Secrets** | `credential`, `network_address`, `device`, `url` | **Remove** (`[removed]`) | No |
| **Personal** | `date_of_birth`, `age`, `health`, `background`, `salary` | **Remove** (`[removed]`) | No |
| **Business** | `job`, `money`, `currency` | **Remove** (`[removed]`) | No |
| **Event** | `attendance_time` | **Remove** (`[removed]`) | No |
| **Temporal** | `date`, `time`, `transaction_date`, `document_date` | **Remove** (`[removed]`) | No |
| **Payment** | `invoice_amount` | **Remove** (`[removed]`) | No |
| **Fallback / unknown** | `unknown_sensitive` | **Remove** in `llm`/`redact`; **Withhold** in `strict` | No |

> `Policy.preset("redact")` removes all 35 categories permanently (zero vault restore).
> `Policy.preset("strict")` removes all known categories, **withholds** `unknown_sensitive`,
> and uses `conflict_policy="withhold"` when two detectors disagree on overlapping spans.

---

## 2. Detector Tier Matrix

| Mode (`model=...`) | Size / Rust RAM | What It Covers Well | Main Trade-Off |
|---|---:|---|---|
| **`rules`** *(default)* | `0 MB` / `33 MB` Py | Emails (incl. obfuscated), Luhn cards, passwords/API keys/bearer tokens, DB URIs, `.env` secrets, cued names/IDs/addresses/phones, opt-in regional IDs | Misses **uncued** people & company names in free-form prose (`63.7%` mSpan / `65.0%` OOD4) |
| **`nano`** (`3.5M` CNN) | `4.2 MB` / `100 MB` | High-volume logs & telemetry (`1,078 docs/s` on 4c Rust); fast Stage-2 cascade filter | Lower clean-text preservation (`C=74.5%`, `G=62.1%`, `H=88.3%`) than transformers |
| **`mini`** (`13.5M` ELECTRA) | `14.3 MB` / `132 MB` | Tiny containers, edge, laptops; highest clean preservation (`C=100%`, `G=82.1%`, `H=97.3%`) | Uncased vocabulary slightly trails cased `base`/`pro` on subtle capitalization cues |
| **`base`** (`16.9M` ModernBERT) | `59.6 MB` / `197 MB` | Recommended default (~90% of apps); `99.3%` high-risk secrets, `9.1 ms` Rust, `100%` C / `96.0%` H clean | Slightly lower Panel B finance recall (`87.4%`) than `mini`/`pro` |
| **`pro`** (`32.1M` ModernBERT) | `102.2 MB` / `304 MB` | Highest recall across all 5 PII panels (`96.7%` mSpan / `96.5%` OOD4 Rust), lowest Panel H FP char (`0.06%`) | ~`2.7×` slower on 1 CPU core than `base` (`24.6 ms` vs `9.1 ms`) |

*(All 4 neural tiers are **ONNX INT8**, zero PyTorch at runtime, hosted publicly under `TheBoringDept` on Hugging Face with SHA-256 pins verified by [`hub.py`](../src/privacy_engine/hub.py).)*

---

## 3. Opt-In Regional Identifier Packs

Disabled by default (`regions=()` keeps global English precision high). Enable any subset via `Policy.preset("llm", regions=["us", "uk", "eu", "sg"])`:

| Pack | Identifiers Covered | Validation / Checksum | Source |
|---|---|---|---|
| **`us`** | SSN, ITIN, ABA routing (cued), US phone, ZIP+4 | SSN area/group/serial rules, ABA mod-10 | [`regional/us.py`](../src/privacy_engine/regional/us.py) |
| **`uk`** | NINO, NHS number (cued or separated), UK postcode, UK phone | NINO invalid prefixes, NHS mod-11 | [`regional/uk.py`](../src/privacy_engine/regional/uk.py) |
| **`eu`** | IBAN, EU VAT (DE/FR/IT/ES/NL/BE/AT/PL/SE/IE) | ISO 7064 mod-97-10 IBAN check | [`regional/eu.py`](../src/privacy_engine/regional/eu.py) |
| **`sg`** | NRIC / FIN, UEN, SG phone, SG postal (`Singapore 123456`) | NRIC/FIN (`S`/`T`/`F`/`G`/`M`) mod-11 | [`regional/sg.py`](../src/privacy_engine/regional/sg.py) |

---

## 4. Surfaces Covered vs. Not Covered Automatically

| Surface | Status | Notes |
|---|---|---|
| Plain strings (`engine.protect`) | **Covered** | Unicode offset-mapped normalization + Pass-2 residual check |
| Nested dicts & JSON (`protect_dict`, `protect_json`, `protect_table`) | **Covered** | Walks strings recursively (depth/size bounded; fails closed on limit breach) |
| Closed prompt templates (`protect_prompt`) | **Covered** | Developer-owned template + strict per-field schema checks |
| Chat messages & OpenAI `tool_calls` (`LLMGuard.protect_messages`) | **Covered** | Handles string content, `{"type": "text"}` blocks, and JSON tool arguments |
| Streaming replies (`stream_restore`) | **Covered** | Buffers split `[[pe:...]]` tokens and re-masks newly emitted sensitive text |
| FastAPI / Starlette JSON bodies (`PrivacyASGIMiddleware`) | **Covered** | `POST`, `PUT`, `PATCH` with `application/json` on configured `paths` |
| Query strings, HTTP headers, cookies | **Not automatic** | Keep user text out of URLs/headers, or call `engine.protect()` manually |
| Multipart uploads, form data, plain-text HTTP bodies, WebSockets | **Not automatic** | `PrivacyASGIMiddleware` passes non-JSON and WebSocket frames through unchanged |
| PDFs, Word/Excel files, images, screenshots, audio | **Not automatic** | Text-only engine — run extraction, OCR, or speech-to-text upstream first |
| System prompts (`role="system"`) | **Off by default** | Pass `protect_system=True` to `LLMGuard.protect_messages()` if system prompts carry user text |

Run the built-in wire-level check anytime (zero API key, strictly loopback `127.0.0.1`):

```sh
python3 -m privacy_engine verify
python3 -m privacy_engine verify --model base
```

---

## 5. Known Limits & Non-Claims

1. **English-only today:** Models are trained and evaluated on English prose, emails, chat, logs, and agent traces. Non-English and non-Latin scripts are out of scope in `0.3.x`.
2. **Statistical detection is `< 100%`:** No neural filter catches every possible sensitive span on unseen distributions. Always combine with least-privilege data design, Layer 2 disclosure budgets when applicable, and spot-checks on your own domain data.
3. **Not a legal certification or formal proof:** Passing tests, `privacy-engine verify`, or the 8-panel benchmark does **not** certify GDPR, HIPAA, SOC 2, or PDPA compliance, and does not provide a differential-privacy guarantee.
4. **Domain-specific PHI & quasi-identifiers:** Clinical Safe Harbor de-identification (rare diseases, telegraphic ICU notes, provider clues) and quasi-identifiers (job title + town + age) require domain-specific validation and stricter policies — general PII filters are not drop-in medical de-identifiers.
5. **Re-identification across multiple calls:** Layer 1 alone cannot stop slow accumulation across separate calls or agents; attach optional Layer 2 (`privacy_engine.disclosure.ActionBudgetGate`) for shared-audience budgets.
6. **Over-masking on everyday prose & numeric IDs:** Real benign prose preservation on Panel G is `76.8–82.1%` (`96.0–97.3%` on Panel H technical docs); `base`/`mini`/`pro` leave far more harmless text intact than older filters, though unlabelled dates/numbers can still be masked conservatively.
