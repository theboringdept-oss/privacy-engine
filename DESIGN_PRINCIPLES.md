# Design Principles

`privacy-engine` is shaped by five empirical lessons from internal controlled
studies on redaction, multi-turn disclosure, and source verification. These
lessons explain **why** the architecture separates local protection, detector
plug-ins, and cumulative disclosure budgets.

> **Scope note.** Internal studies used synthetic and public-benchmark English
> splits under offline CPU conditions. No empirical test implies regulatory
> certification, differential privacy, or a universal safety rate.

## 1. Single-message redaction does not stop cumulative inference

Filtering each message in isolation still lets a recipient that sees multiple
calls combine individually permitted facts (e.g. date + role + branch) to
re-identify a subject. In controlled multi-message simulations, remembering
prior disclosures per **observer pool** (not per session) eliminated those
linkable combinations when audience membership was accurate — whereas
forgetting across session resets restored every exposure.

**What this means in code:** `Session` isolates pseudonymisation tokens for
one conversation; `privacy_engine.disclosure.Journal` tracks cumulative calls
and label combinations across sessions, purposes, and shared observer pools.

## 2. Observable refusal ("silence") leaks information

When a recipient expects a reply on a schedule, withholding a message signals
something about the underlying record — and in some cases identifies the
person whose record was *not* withheld. Attempting to hide silence at cohort
level sharply reduced workflow completion, and over-broad multi-field contracts
became impossible to satisfy safely regardless of detector accuracy.

**What this means in code:** shrink what the receiver needs rather than hoping
a filter can patch an over-broad contract. `ActionBudgetPolicy` and
`DisclosurePolicy` expose an explicit `visibility="scheduled"` setting that
refuses outbound actions where silence itself is an observable channel.

## 3. Prefer local computation and minimal disclosure

When a host only needs to know whether two values match or whether a reading is
within bounds, comparing locally emits zero outbound data. When a remote desk
genuinely must act, sending a single authorised Boolean or purpose-bound ticket
discloses far less than raw amounts, dates, or free-form prose.

**What this means in code:** Layer 1 (`PrivacyEngine`, `LLMGuard`) keeps raw
values local with random per-session pseudonyms; Layer 2 (`Gateway`) supports
`output="local"` comparisons, `output="decision"` Booleans, and strictly
checked `output="exact"` projections.

## 4. Authoritative provenance beats neural guessing for identical values

When the same literal value appears multiple times in prose (for example, a
quotation, a superseded invoice, and the current invoice all carrying the same
amount), a text-only neural ranker performed worse than simple lexical cues and
could confidently pick the superseded record. Direct verification against an
immutable versioned record resolved every supported case faster and with zero
unsupported uses.

**What this means in code:** detectors can **veto** or propose spans; only
host-authenticated `Binding` / `Field` records (or explicit host callbacks)
can authorise retaining or disclosing exact facts.

## 5. Fail-closed security kernel, honest detector trade-offs

Rule-only baselines are fast (sub-millisecond on short inputs) and strong on
structured identifiers, but miss uncued person names and organisations in
unstructured prose. In internal CPU benchmarks comparing native `Tagger` ONNX
exports against larger external detectors on pinned English splits:

| Detector family | Strengths | Trade-offs |
|---|---|---|
| Built-in rules (`model="rules"`) | Zero deps, instant load, strong on structured IDs/credentials/checksums | Misses uncued names & orgs in free text; never rely on rules alone for unrestricted prose |
| Native `Tagger` ONNX (900K / 3.46M, CPU) | Very low CPU latency (~2.5–4 ms p50) and small RAM (~70–100 MB); high span coverage on in-distribution English | Hash-based features degrade on out-of-distribution text and over-mask clean prose relative to full pretrained transformers |
| Pretrained transformers / GLiNER / Presidio (pluggable) | Stronger generalisation on uncued names and novel prose | Much heavier startup, RAM (~0.5–3+ GB), and CPU latency (~20–1,200 ms p50) |

**What this means in code:**
- `PrivacyEngine()` works out of the box with zero dependencies and explicit
  deterministic defaults (`model="rules"`, global `regions=()`, `conflict_policy="most_specific"`).
- Explicitly requesting `model="native"`, a local ONNX directory, or a
  pluggable detector **never** silently downgrades to rules if the model, hash
  pin, or runtime is missing — it raises `ModelUnavailable`.
- Every detection pass goes through a delimiter-barrier Pass-2 residual check,
  cross-field echo detection, cross-turn remembered-value detection, and strict
  restoration validation.
- Empirical metrics should always report **released vs. withheld denominators**,
  **clean-text false-positive / alteration cost**, and **per-document CPU cost**
  together — withholding everything can make exposure look artificially low.
