"""Shared dataset loader, canonical label mapping, and clean PII-free negatives.

Strictly keeps training/dev/cal splits separated from held-out evaluation sets
(OpenPII validation, Nemotron test, Gretel Finance English_test).
"""

from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import zlib

from privacy_engine.taxonomy import CATEGORIES

# Canonical mapping from OpenPII / Nemotron / Gretel labels -> privacy_engine CATEGORIES.
_GROUPS: dict[str, str] = {
    "person": (
        "title surname givenname first_name middle_name last_name full_name name "
        "person person_name honorific contact_name customer_name user_name_full "
        "private_person"
    ),
    "organisation": (
        "organisation organization org bankname bank_name company company_name "
        "employer merchant_name institution_name"
    ),
    "email": "email email_address private_email",
    "phone": "telephonenum phone phone_number telephone fax_number fax mobile_number private_phone",
    "address": (
        "address street_address street buildingnum home_address billing_address "
        "mailing_address private_address"
    ),
    "location": "city state county country coordinate coordinates local_latlng location state_or_region gps",
    "postal_code": "postcode zipcode postal_code zip_code postal",
    "employee_id": "employee_id staff_id",
    "national_id": (
        "national_id idcardnum socialnum number_ssn ssn us_ssn driverlicensenum "
        "driver_license drivers_license us_driver_license certificate_license_number "
        "license_number government_id id_number nhs"
    ),
    "tax_id": "taxnum tax_id tin itin us_itin vat_number gst_number utr",
    "passport": "passportnum passport_number passport us_passport",
    "bank_account": (
        "accountnum account_number bank_account us_bank_number bank_routing_number "
        "routing_number aba swift_bic swift bic iban iban_code bban"
    ),
    "credit_card": (
        "creditcardnumber credit_debit_card credit_card credit_card_number "
        "card_number card card_cvv cvv cvc security_code credit_card_security_code"
    ),
    "account_reference": (
        "unique_id unique_identifier customer_id member_id reference account_id "
        "account_ref identifier order_number invoice_number policy_number medical_id"
    ),
    "username": "username user_name handle login",
    "credential": (
        "api_key pin http_cookie password secret access_token auth_token "
        "private_key pem_private_key bearer_token bearer database_uri"
    ),
    "network_address": "ipv4 ipv6 ip_address mac_address mac ip",
    "device": "device_identifier vehicle_identifier license_plate us_license_plate plate imei vin",
    "url": "url website private_url",
    "health": (
        "biometric_identifier blood_type health_plan_beneficiary_number allergies "
        "weight height medical_record_number diagnosis health_condition"
    ),
    "background": (
        "education_level gender race_ethnicity religious_belief political_view "
        "sexuality sex language nationality ethnicity nrp"
    ),
    "job": "occupation employment_status job_title role",
    "date_of_birth": "date_of_birth birth_date dob birthday",
    "age": "age",
    "date": "date date_time private_date",
    "time": "time timezone",
    "money": "amount financial monetary_amount",
    "currency": "currency",
    "salary": "salary",
    "transaction_date": "transaction_date",
    "document_date": "document_date",
    "unknown_sensitive": "sensitive_date expiration_date expiry_date private other_pii quasi_identifier",
}
LABEL_MAP: dict[str, str] = {
    alias: cat for cat, aliases in _GROUPS.items() for alias in aliases.split()
}
assert set(LABEL_MAP.values()) <= set(CATEGORIES)

CRITICAL_CATEGORIES = frozenset((
    "national_id",
    "passport",
    "tax_id",
    "employee_id",
    "bank_account",
    "credit_card",
    "credential",
))

_SG_NRIC_RE = re.compile(r"^[STFGM][0-9]{7}[A-Z]$", re.I)


def map_label(raw: str, value: str = "") -> str | None:
    """Map an upstream dataset label into ``CATEGORIES`` (or ``None`` if unsupported)."""
    key = raw.strip().lower().replace("-", "_").replace(" ", "_")
    # Strip BIO prefix if present.
    if len(key) > 2 and key[1] == "_" and key[0] in ("b", "i", "e", "s"):
        key = key[2:]
    mapped = LABEL_MAP.get(key)
    if mapped is None:
        if key in CATEGORIES[1:]:
            mapped = key
        else:
            # Fuzzy fallbacks for Gretel / custom schemas
            if any(w in key for w in ("password", "pin", "api_key", "secret", "token", "cvv", "cvc")):
                mapped = "credential"
            elif any(w in key for w in ("iban", "bban", "swift", "bic", "routing", "bank_account")):
                mapped = "bank_account"
            elif "credit_card" in key or "card_number" in key:
                mapped = "credit_card"
            elif "ssn" in key or "national" in key or "passport" in key or "driver" in key:
                mapped = "national_id"
            elif "email" in key:
                mapped = "email"
            elif "phone" in key or "fax" in key:
                mapped = "phone"
            elif "address" in key or "street" in key:
                mapped = "address"
            elif "company" in key or "org" in key or "bank" in key:
                mapped = "organisation"
            elif "name" in key:
                mapped = "person"
            else:
                return None
    if mapped in ("national_id", "tax_id") and value and _SG_NRIC_RE.fullmatch(value.strip()):
        return "national_id"
    return mapped


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()


def _clean_spans(text: str, raw_spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Keep valid non-overlapping spans sorted by start offset."""
    n = len(text)
    valid = []
    for a, b, cat in raw_spans:
        if 0 <= a < b <= n and text[a:b].strip():
            valid.append((int(a), int(b), cat))
    # Sort longest-first on ties; drop strict overlaps
    valid.sort(key=lambda s: (s[0], -(s[1] - s[0])))
    out = []
    last_end = 0
    for a, b, cat in valid:
        if a >= last_end:
            out.append((a, b, cat))
            last_end = b
    return out


def iter_openpii(path: Path, *, max_rows: int | None = None, max_chars: int = 1600):
    """Yield normalised records ``{text, spans: [(a,b,cat)], source}`` from OpenPII jsonl.gz."""
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            text = row.get("source_text", "")
            if not text or len(text) > max_chars:
                continue
            raw_spans = []
            for m in row.get("privacy_mask", []):
                a, b, lbl = int(m["start"]), int(m["end"]), str(m["label"])
                cat = map_label(lbl, text[a:b])
                if cat is not None:
                    raw_spans.append((a, b, cat))
            spans = _clean_spans(text, raw_spans)
            yield {"text": text, "spans": spans, "source": "openpii"}
            count += 1
            if max_rows is not None and count >= max_rows:
                break


def iter_nemotron(path: Path, *, max_rows: int | None = None, max_chars: int = 1600, seed: int = 42):
    """Yield normalised records from Nemotron-PII parquet (shuffled deterministically)."""
    import ast
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["text", "spans"])
    n = table.num_rows
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    texts = table["text"]
    spans_col = table["spans"]
    count = 0
    for i in idxs:
        text = texts[i].as_py() or ""
        if not text or len(text) > max_chars:
            continue
        raw_val = spans_col[i].as_py()
        if isinstance(raw_val, str):
            raw_list = ast.literal_eval(raw_val) if raw_val.strip() else []
        else:
            raw_list = raw_val or []
        raw_spans = []
        for m in raw_list:
            a, b, lbl = int(m["start"]), int(m["end"]), str(m["label"])
            cat = map_label(lbl, text[a:b])
            if cat is not None:
                raw_spans.append((a, b, cat))
        spans = _clean_spans(text, raw_spans)
        yield {"text": text, "spans": spans, "source": "nemotron"}
        count += 1
        if max_rows is not None and count >= max_rows:
            break


def load_gretel(path: Path, *, max_rows: int = 500, seed: int = 20261230):
    """Load Gretel synthetic_pii_finance_multilingual English_test parquet records."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["generated_text", "pii_spans"])
    idxs = list(range(table.num_rows))
    random.Random(seed).shuffle(idxs)
    out = []
    for i in idxs:
        text = table["generated_text"][i].as_py() or ""
        if not text:
            continue
        raw_json = table["pii_spans"][i].as_py()
        entries = json.loads(raw_json) if isinstance(raw_json, str) else (raw_json or [])
        raw_spans = []
        for m in entries:
            a, b, lbl = int(m["start"]), int(m["end"]), str(m["label"])
            cat = map_label(lbl, text[a:b])
            if cat is not None:
                raw_spans.append((a, b, cat))
        spans = _clean_spans(text, raw_spans)
        if not spans:
            continue
        out.append({
            "text": text,
            "spans": [
                {"start": a, "end": b, "value": text[a:b], "label": cat}
                for a, b, cat in spans
            ],
            "source": "gretel_finance",
        })
        if len(out) >= max_rows:
            break
    return out


# ---------------------------------------------------------------------------
# Clean PII-free negative generator (TRAINING ONLY — strictly disjoint from
# Evaluation Panel C domains/vocabulary!).
# ---------------------------------------------------------------------------

_TR_TOPICS = (
    "cache invalidation", "write-ahead logging", "query planning", "vector indexing",
    "connection pooling", "retry backoff", "blue-green rollout", "schema migration",
    "compression ratio", "queue depth", "garbage collection", "memory alignment",
    "branch prediction", "SIMD batching", "packet framing", "circuit breaking",
    "canary deployment", "health probes", "rate limiting", "cold start latency",
    "lock contention", "zero-copy IO", "ring buffering", "snapshot compaction",
    "binary serialization", "buffer pooling", "thread scheduling", "index pruning",
)
_TR_PRODUCTS = (
    "Vector Core", "Data Vault", "Stream Pulse", "Grid Engine", "Metric Store",
    "Build Runner", "Edge Router", "Query Studio", "Cache Mesh", "Trace Relay",
    "Node Kernel", "Disk Journal", "Pipe Forge", "Index Engine", "Core Runtime",
    "Green Energy", "Public Library", "National Park", "River Valley", "Wind Turbine",
    "Granite Bridge", "Cedar Forest", "Copper Grid", "Thermal Pump",
)
_TR_GROUPS = (
    "engineering unit", "platform crew", "infrastructure desk", "systems lab",
    "architecture panel", "reliability squad", "runtime working group", "review panel",
)
_TR_ACTIONS = (
    "reduced median latency by", "increased sustained throughput by",
    "lowered tail memory usage by", "improved cache hit ratio by",
    "trimmed cold startup overhead by", "decreased disk write amplification by",
    "cut serialization overhead by", "stabilized p99 tail delay by",
)
_TR_VERBS = (
    "review", "benchmark", "verify", "document", "schedule", "inspect", "monitor", "profile",
    "validate", "audit", "compare", "archive",
)
_TR_STATUS = ("Active", "Pending", "Completed", "Archived", "Queued", "Healthy", "Degraded", "Passed", "Idle")
_TR_MONTHS = (
    "Q1 Revenue", "Q2 Planning", "Q3 Review", "Q4 Forecast", "Sprint 14", "Sprint 19",
    "Cycle Nine", "Release 4.2", "Build 812", "Monday Evening", "Wednesday Noon",
    "Thursday Morning", "Spring Roadmap", "Stage Three", "Python 3.11", "Rust 1.84",
)
_TR_TERMS = (
    "Configuration", "Documentation", "Diagnostics", "Throughput", "Settings",
    "Permissions", "Architecture", "Benchmarks", "Telemetry", "Checkpoints",
    "Validation", "Availability", "Concurrency", "Serialization", "Compatibility",
    "Operating Margin", "Capital Reserve", "Clause 7", "Annex B", "Section 9",
)
_TR_DAYS = ("weekday mornings", "overnight windows", "scheduled intervals", "maintenance cycles", "off-peak hours")
_TR_METRICS = ("12%", "18%", "24%", "31%", "7.5%", "42%", "9 ms", "140 ops/sec", "2.4x", "64 MB", "204 ms", "3.8 GB")
_TR_CONFIGS = (
    "pool_size=32", "timeout_ms=500", "max_retries=3", "batch_limit=128",
    "workers=4", "buffer_kb=256", "log_level=info", "mode=strict",
    "compression=zstd", "flush_sec=15", "queue_cap=1024", "cache_ttl=60",
)
_TR_ENDPOINTS = (
    "POST /api/v1/health", "GET /v1/metrics", "PUT /v1/config/reload",
    "HEAD /readyz", "GET /internal/stats", "POST /jobs/compact",
)
_TR_CODES = ("HTTP 200", "HTTP 201", "HTTP 204", "HTTP 304", "Exit 0", "Status OK")
_TR_TEMPLATES = (
    "During {period}, the {grp} focused on {topic} inside {prod}. "
    "Enabling the updated pipeline {act} {metric} with zero schema changes.",
    "Module Status: {status}. Please {verb} the {term} notes for {prod} before the next "
    "rollout covering {topic} and {topic2}.",
    "{prod} Overview: {topic} works alongside {topic2} to keep queue latency predictable. "
    "Recommended defaults include {cfg} and {cfg2}.",
    "Technical FAQ — Why does {prod} report {status} during {day}? "
    "Because background {topic} waits until {cfg} finishes flushing pending buffers.",
    "Summary for {period}: {verb} {topic} results, confirm {term} flags remain unchanged, "
    "and note that upgrading {prod} {act} {metric}.",
    "{code} | Service: {prod} | Check: {term} | Window: {period} | State: {status}. "
    "No operator action is required unless {topic} exceeds threshold.",
    "In this chapter we explain how {topic} differs from {topic2}. "
    "Modern runtimes rely on {term} tables and {cfg} rather than manual tuning.",
    "Checklist: 1) {verb} {prod} {term}. 2) Verify {cfg}. 3) Compare {metric} across {day}. "
    "4) Keep {topic} enabled for consistent results.",
    "Notice: Scheduled {topic} maintenance runs during {day}. "
    "Read-only queries to {prod} remain {status}; writes retry automatically after {metric}.",
    "Benchmark notes for {period}: tested {topic} and {topic2} with {cfg}. "
    "Overall efficiency improved by {metric} without altering the public interface.",
    "Endpoint Spec: {ep} returns {code} with body format UTF-8 text. "
    "See {prod} {term} for {topic} timeout rules.",
    "Does {prod} require {cfg} when enabling {topic}? "
    "No. Standard {period} builds automatically adjust {topic2} defaults.",
    "Should operators {verb} {term} after updating to {period}? "
    "Yes. Confirm {code} on {ep} and check that {metric} remains stable.",
    "Can {topic} run concurrently with {topic2} on {prod}? "
    "Yes, provided {cfg} and {cfg2} stay within documented bounds.",
    "How does {prod} handle {topic} during {day}? "
    "Workers switch to {status} mode and pause compaction until {metric} clears.",
    "Policy Draft — {term}: Resources under {prod} follow standard controls set by the {grp}. "
    "Revisions take effect in {period}.",
    "Financial Note ({period}): Operating Margin remained steady after trimming {topic} waste "
    "on {prod}. Hardware spend moved by {metric}.",
    "YAML Config:\nservice: {prod}\nsetting: {cfg}\nfallback: {cfg2}\nstatus: {status}\n",
    "XML Fragment: <module name=\"{prod}\" state=\"{status}\"><param>{cfg}</param></module>",
    "CSV Export: module,state,metric,window\n{prod},{status},{metric},{period}\n",
    "| Subsystem | Owner | Milestone | State |\n| {prod} | {grp} | {period} | {status} |\n"
    "Focus: {topic} and {topic2}.",
    "Changelog ({period}): Added {topic} support to {prod}. "
    "Fixed edge case in {topic2} affecting {cfg}.",
    "Regional Overview: {prod} serves facilities near {prod2}. "
    "Field teams scheduled {topic} inspections for {day}.",
    "Architecture Brief: {term} separates {topic} from {topic2}. "
    "Verification via {ep} yields {code} in {metric}.",
)


def generate_training_clean_negatives(count: int, *, seed: int = 9001) -> list[dict]:
    """Generate diverse, zero-PII English training docs (disjoint from Eval Panel C)."""
    rng = random.Random(seed)
    out: list[dict] = []
    for _ in range(count):
        n_sentences = rng.choice((1, 1, 2, 2, 3))
        parts = []
        for _ in range(n_sentences):
            tmpl = rng.choice(_TR_TEMPLATES)
            t1, t2 = rng.sample(_TR_TOPICS, 2)
            p1, p2 = rng.sample(_TR_PRODUCTS, 2)
            c1, c2 = rng.sample(_TR_CONFIGS, 2)
            parts.append(tmpl.format(
                period=rng.choice(_TR_MONTHS),
                topic=t1,
                topic2=t2,
                prod=p1,
                prod2=p2,
                grp=rng.choice(_TR_GROUPS),
                act=rng.choice(_TR_ACTIONS),
                metric=rng.choice(_TR_METRICS),
                status=rng.choice(_TR_STATUS),
                verb=rng.choice(_TR_VERBS),
                term=rng.choice(_TR_TERMS),
                day=rng.choice(_TR_DAYS),
                cfg=c1,
                cfg2=c2,
                ep=rng.choice(_TR_ENDPOINTS),
                code=rng.choice(_TR_CODES),
            ))
        out.append({"text": " ".join(parts), "spans": [], "source": "clean_neg_train"})
    return out


def build_splits(
    *,
    openpii_train_path: Path,
    nem_train_path: Path,
    exclude_digests: set[str],
    n_openpii_train: int = 12000,
    n_nem_train: int = 12000,
    n_clean_train: int = 5500,
    n_dev_per_source: int = 400,
    n_cal_per_source: int = 400,
    n_clean_dev: int = 150,
    n_clean_cal: int = 150,
    max_chars: int = 1200,
    seed: int = 20261230,
) -> dict[str, list[dict]]:
    """Build strictly disjoint train / dev / cal splits from training files only."""
    rng = random.Random(seed)
    seen = set(exclude_digests)

    def pull(iterator, need_total):
        buf = []
        for row in iterator:
            h = text_digest(row["text"])
            if h in seen:
                continue
            seen.add(h)
            buf.append(row)
            if len(buf) >= need_total:
                break
        rng.shuffle(buf)
        return buf

    op_need = n_openpii_train + n_dev_per_source + n_cal_per_source
    nm_need = n_nem_train + n_dev_per_source + n_cal_per_source

    op_rows = pull(iter_openpii(openpii_train_path, max_chars=max_chars), op_need)
    nm_rows = pull(iter_nemotron(nem_train_path, max_chars=max_chars, seed=seed), nm_need)
    cl_rows = generate_training_clean_negatives(
        n_clean_train + n_clean_dev + n_clean_cal, seed=seed + 7
    )

    train = (
        op_rows[:n_openpii_train]
        + nm_rows[:n_nem_train]
        + cl_rows[:n_clean_train]
    )
    dev = (
        op_rows[n_openpii_train : n_openpii_train + n_dev_per_source]
        + nm_rows[n_nem_train : n_nem_train + n_dev_per_source]
        + cl_rows[n_clean_train : n_clean_train + n_clean_dev]
    )
    cal = (
        op_rows[n_openpii_train + n_dev_per_source :]
        + nm_rows[n_nem_train + n_dev_per_source :]
        + cl_rows[n_clean_train + n_clean_dev :]
    )
    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(cal)

    # Sanity stats
    for split_name, rows in (("train", train), ("dev", dev), ("cal", cal)):
        c = Counter(r["source"] for r in rows)
        print(f"Split {split_name:5s}: total={len(rows)} by_source={dict(c)}")
    return {"train": train, "dev": dev, "cal": cal}


# ---------------------------------------------------------------------------
# Phase 5: MinHash near-deduplication + permissive multi-domain loaders
# ---------------------------------------------------------------------------

_EN_STOP_RE = re.compile(r"\b(the|and|for|with|that|this|from|have|your|will|please|was|are)\b", re.I)
_NON_EN_STOP_RE = re.compile(r"\b(le|la|les|des|est|une|dans|pour|avec|sur|vous|nous|der|die|das|und|ich|mit)\b", re.I)
_WORD_RE = re.compile(r"[a-z0-9]+")
_MH_PRIME = (1 << 61) - 1
_MH_PARAMS = tuple(
    (
        (2654435761 + i * 40503) % _MH_PRIME,
        (1013904223 + i * 2246822519) % _MH_PRIME,
    )
    for i in range(64)
)
_MH_BANDS = 16
_MH_ROWS = 4  # 16 * 4 = 64 hashes


def _is_strict_english(text: str) -> bool:
    if not text:
        return False
    if len(_EN_STOP_RE.findall(text)) < 2:
        return False
    if _NON_EN_STOP_RE.findall(text):
        return False
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return non_ascii <= max(2, len(text) // 100)


def _shingles(text: str, k: int = 5) -> set[int]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < k:
        return {zlib.crc32(" ".join(toks).encode("utf-8")) & 0xFFFFFFFF} if toks else set()
    return {zlib.crc32(" ".join(toks[i : i + k]).encode("utf-8")) & 0xFFFFFFFF for i in range(len(toks) - k + 1)}


def minhash_signature(text: str, k: int = 5) -> tuple[int, ...] | None:
    """Compute a 64-hash MinHash signature over lowercase word k-shingles."""
    sh = _shingles(text, k=k)
    if not sh:
        return None
    sig = []
    for a, b in _MH_PARAMS:
        best = _MH_PRIME
        for x in sh:
            v = (a * x + b) % _MH_PRIME
            if v < best:
                best = v
        sig.append(best)
    return tuple(sig)


class MinHashIndex:
    """Fast LSH-banded MinHash index for near-duplicate rejection against holdouts."""

    def __init__(self, threshold: float = 0.75):
        self.threshold = threshold
        self._sigs: list[tuple[int, ...]] = []
        self._buckets: list[dict[tuple[int, ...], list[int]]] = [{} for _ in range(_MH_BANDS)]

    def add(self, text: str) -> None:
        sig = minhash_signature(text)
        if sig is None:
            return
        idx = len(self._sigs)
        self._sigs.append(sig)
        for bi in range(_MH_BANDS):
            band = sig[bi * _MH_ROWS : (bi + 1) * _MH_ROWS]
            self._buckets[bi].setdefault(band, []).append(idx)

    def matches(self, text: str) -> bool:
        sig = minhash_signature(text)
        if sig is None:
            return False
        candidates: set[int] = set()
        for bi in range(_MH_BANDS):
            band = sig[bi * _MH_ROWS : (bi + 1) * _MH_ROWS]
            hits = self._buckets[bi].get(band)
            if hits:
                candidates.update(hits)
        for ci in candidates:
            other = self._sigs[ci]
            same = sum(1 for x, y in zip(sig, other) if x == y)
            if same / len(sig) >= self.threshold:
                return True
        return False


def _prefix_key(text: str, n: int = 6) -> str:
    return " ".join(_WORD_RE.findall(text.lower())[:n])


def _parse_struct(val):
    import ast

    if val is None:
        return []
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s:
        return []
    try:
        return json.loads(s)
    except Exception:
        return ast.literal_eval(s)


def iter_gretel_en(path: Path, *, max_rows: int | None = None, max_chars: int = 1600, seed: int = 42):
    """Yield normalised records from ``gretelai/gretel-pii-masking-en-v1`` train parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["text", "entities"])
    idxs = list(range(table.num_rows))
    random.Random(seed).shuffle(idxs)
    texts = table["text"]
    ents_col = table["entities"]
    count = 0
    for i in idxs:
        text = texts[i].as_py() or ""
        if not text or len(text) > max_chars:
            continue
        ents = _parse_struct(ents_col[i].as_py())
        if not ents:
            continue
        raw_spans: list[tuple[int, int, str]] = []
        ambiguous = False
        for e in ents:
            val = str(e.get("entity", ""))
            types = e.get("types") or []
            if not val or not types:
                continue
            cat = map_label(str(types[0]), val)
            if cat is None:
                continue
            pos = text.find(val)
            if pos < 0:
                continue
            # Check conflicting multiple occurrences only on short common tokens.
            nxt = text.find(val, pos + 1)
            if nxt >= 0 and len(val) < 4:
                ambiguous = True
                break
            while pos >= 0:
                raw_spans.append((pos, pos + len(val), cat))
                pos = text.find(val, pos + len(val))
        if ambiguous:
            continue
        spans = _clean_spans(text, raw_spans)
        if not spans:
            continue
        yield {"text": text, "spans": spans, "source": "gretel_en"}
        count += 1
        if max_rows is not None and count >= max_rows:
            break


def iter_gravitee_en(
    path: Path,
    *,
    max_rows: int | None = None,
    max_chars: int = 1600,
    seed: int = 42,
    allowed_sources: tuple[str, ...] = (
        "DataikuNLP/kiji-pii-training-data",
        "urchade/synthetic-pii-ner-mistral-v1",
        "beki/privy",
    ),
):
    """Yield strict-English records from Gravitee parquet, EXCLUDING Gretel datasets."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["text", "spans", "language", "source"])
    allowed = set(allowed_sources)
    idxs = list(range(table.num_rows))
    random.Random(seed).shuffle(idxs)
    texts = table["text"]
    spans_col = table["spans"]
    langs = table["language"]
    srcs = table["source"]
    count = 0
    for i in idxs:
        src = srcs[i].as_py()
        if src not in allowed or langs[i].as_py() != "en":
            continue
        text = texts[i].as_py() or ""
        if not text or len(text) > max_chars or not _is_strict_english(text):
            continue
        raw_list = _parse_struct(spans_col[i].as_py())
        raw_spans: list[tuple[int, int, str]] = []
        for s in raw_list:
            a, b = int(s["start"]), int(s["end"])
            cat = map_label(str(s["label"]), text[a:b])
            if cat is not None:
                raw_spans.append((a, b, cat))
        spans = _clean_spans(text, raw_spans)
        if not spans:
            continue
        short_src = "gravitee_kiji" if "kiji" in src else ("gravitee_urchade" if "urchade" in src else "gravitee_privy")
        yield {"text": text, "spans": spans, "source": short_src}
        count += 1
        if max_rows is not None and count >= max_rows:
            break


def iter_tamarillo(path: Path, *, max_rows: int | None = None, max_chars: int = 1600, seed: int = 42):
    """Yield normalised records from ``Tamarillo/agent-pii-secrets-2026`` qwen3_train.jsonl."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)
    count = 0
    for r in rows:
        text = r.get("text", "")
        if not text or len(text) > max_chars:
            continue
        raw_spans: list[tuple[int, int, str]] = []
        for s in r.get("spans", []):
            a, b = int(s["start"]), int(s["end"])
            cat = map_label(str(s["label"]), text[a:b])
            if cat is not None:
                raw_spans.append((a, b, cat))
        spans = _clean_spans(text, raw_spans)
        if not spans:
            continue
        yield {"text": text, "spans": spans, "source": "tamarillo"}
        count += 1
        if max_rows is not None and count >= max_rows:
            break


def iter_piitrace(path: Path, *, max_rows: int | None = None, max_chars: int = 1600, seed: int = 42):
    """Yield flattened per-turn records from ``perplexity-ai/PII-TRACE`` train.parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(path, columns=["turns", "spans"])
    out = []
    for turns, spans_list in zip(table["turns"].to_pylist(), table["spans"].to_pylist()):
        by_key: dict[tuple[int, str], list[tuple[int, int, str]]] = {}
        for s in (spans_list or []):
            t_idx = int(s.get("turn", -1))
            src = str(s.get("source", "user"))
            by_key.setdefault((t_idx, src), []).append((int(s["start"]), int(s["end"]), str(s["label"])))
        for t in (turns or []):
            t_idx = int(t.get("turn", -1))
            for role_key in ("user", "assistant"):
                txt = t.get(role_key)
                if not txt or len(txt) > max_chars:
                    continue
                raw_spans: list[tuple[int, int, str]] = []
                for a, b, lbl in by_key.get((t_idx, role_key), []):
                    cat = map_label(lbl, txt[a:b])
                    if cat is not None:
                        raw_spans.append((a, b, cat))
                spans = _clean_spans(txt, raw_spans)
                if spans:
                    out.append({"text": txt, "spans": spans, "source": "piitrace"})
    random.Random(seed).shuffle(out)
    for row in out[:max_rows] if max_rows is not None else out:
        yield row


def iter_real_clean(path: Path, *, max_rows: int | None = None, max_chars: int = 1200, seed: int = 42):
    """Yield verified zero-PII real prose paragraphs from a JSONL file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(seed).shuffle(rows)
    count = 0
    for r in rows:
        text = r.get("text", "")
        if not text or len(text) > max_chars:
            continue
        yield {"text": text, "spans": [], "source": r.get("source", "real_clean")}
        count += 1
        if max_rows is not None and count >= max_rows:
            break


_HN_NOUNS = (
    "compiler", "runtime", "profiler", "scheduler", "kernel", "chassis", "fixture",
    "color profile", "benchmark", "index", "codec", "router", "adapter", "parser",
    "driver", "plugin", "scanner", "planner", "ledger", "gateway", "buffer", "cache",
)
_HN_CODENAMES = (
    "Mercury", "Apollo", "Madison", "Lincoln", "Jefferson", "Cascade", "Kestrel",
    "Juniper", "Boreal", "Cinder", "Quarry", "Falcon", "Tundra", "Harbor", "Granite",
    "Spruce", "Cobalt", "Basalt", "Saffron", "Onyx", "Vesper", "Ridge", "Alder",
)
_HN_LICENSES = (
    "Apache License 2.0", "MIT License", "MIT License 1.0", "BSD 3-Clause",
    "BSD 2-Clause", "MPL 2.0", "ISC License", "CC BY 4.0", "CC0 1.0", "LGPL 2.1",
)
_HN_COMPONENTS = (
    "SDK", "CLI", "runtime", "library", "wheel", "container", "spec", "package",
    "firmware", "firmware image", "module", "toolchain", "engine", "connector",
)


def generate_hard_operational_negatives(count: int, *, seed: int = 42026) -> list[dict]:
    """Generate zero-PII dev/operational strings (NO dates, times, or IPv4 addresses!)."""
    rng = random.Random(seed)
    hex_chars = "0123456789abcdef"
    alpha_up = "ABCDEFGHJKLMNPQRSTUVWXYZ"

    def rhex(n: int) -> str:
        return "".join(rng.choice(hex_chars) for _ in range(n))

    def rcode(pfx: str, digits: int = 5) -> str:
        return f"{pfx}-{rng.randint(10 ** (digits - 1), 10 ** digits - 1)}"

    def ralpha(n: int) -> str:
        return "".join(rng.choice(alpha_up) for _ in range(n))

    templates = (
        lambda: f"Upgrade the {rng.choice(_HN_COMPONENTS)} to version {rng.randint(1, 9)}.{rng.randint(0, 29)}.{rng.randint(0, 19)}.{rng.randint(0, 9)}; build {rcode('rc', 2)}-rev{rng.randint(1, 9)}.",
        lambda: f"Release notes for kernel {rng.randint(4, 7)}.{rng.randint(1, 19)}.{rng.randint(0, 49)}.{rng.randint(0, 9)} and {rng.choice(_HN_CODENAMES)} {rng.choice(_HN_NOUNS)} v{rng.randint(1, 5)}.{rng.randint(0, 14)}.",
        lambda: f"Code in this {rng.choice(_HN_COMPONENTS)} is distributed under the {rng.choice(_HN_LICENSES)}. See NOTICE for third-party attribution.",
        lambda: f"Licensed under {rng.choice(_HN_LICENSES)}; {rng.choice(_HN_COMPONENTS)} compatibility verified on {rng.choice(_HN_CODENAMES)} {rng.choice(_HN_NOUNS)}.",
        lambda: f"Commit {rhex(12)} fixed the retry loop; artifact sha256 {rhex(64)} and crc32 {rhex(8)} passed CI.",
        lambda: f"Digest check OK: sha256={rhex(32)}{rhex(32)} for {rng.choice(_HN_COMPONENTS)} tarball build-{rng.randint(100, 999)}.",
        lambda: f"SKU {ralpha(2)}-{rng.randint(1000, 9999)} and Part number {rng.randint(1000, 9999)}-{rng.randint(1000, 9999)} moved to warehouse bay {rng.randint(1, 48)}, lot {ralpha(1)}-{rng.randint(1000, 9999)}.",
        lambda: f"Batch {ralpha(1)}-{rng.randint(1000, 9999)} passed inspection; reference {rcode('PO', 5)} covers {rng.randint(2, 40)} units in bin {ralpha(2)}{rng.randint(10, 99)}.",
        lambda: f"Ticket {ralpha(1)}-{rng.randint(1000, 9999)} linked to Invoice {rcode('INV', 5)} and Order #{rng.randint(100000, 999999)}.",
        lambda: f"Container {ralpha(4)}-{rng.randint(1000, 9999)} cleared staging; Tracking ID {ralpha(3)}-{rng.randint(100000, 999999)}, seal {rng.randint(10000, 99999)}.",
        lambda: f"Room {rng.randint(100, 599)}-{ralpha(1)} on floor {rng.randint(1, 12)} holds the {rng.choice(_HN_CODENAMES)} {rng.choice(_HN_NOUNS)} rack (asset tag {ralpha(2)}{rng.randint(1000, 9999)}).",
        lambda: f"The {rng.choice(_HN_CODENAMES)} {rng.choice(_HN_NOUNS)} outperformed the {rng.choice(_HN_CODENAMES)} {rng.choice(_HN_NOUNS)} by {rng.randint(2, 35)} percent on synthetic workloads.",
        lambda: f"Order #{rng.randint(10000, 999999)} references catalog code {rng.randint(1000, 9999)}-{rng.randint(1000, 9999)} and model {rng.choice(_HN_CODENAMES)}-{rng.randint(10, 99)}.",
        lambda: f"Internal reference {rng.randint(1000000, 999999999)} tracks doc rev {rng.randint(1, 20)}.{rng.randint(0, 9)} for the {rng.choice(_HN_CODENAMES)} {rng.choice(_HN_NOUNS)}.",
        lambda: f"See {rng.choice(_HN_CODENAMES)} documentation section {rng.randint(1, 9)}.{rng.randint(1, 9)} for {rng.choice(_HN_NOUNS)} flags (--threads {rng.randint(1, 8)}, --batch {rng.choice((8, 16, 32, 64))}).",
    )
    out: list[dict] = []
    for _ in range(count):
        out.append({"text": rng.choice(templates)(), "spans": [], "source": "hard_op_neg"})
    return out


def build_multidomain_splits(
    *,
    exclude_texts: list[str],
    openpii_train_path: Path,
    nem_train_path: Path,
    gretel_en_path: Path | None = None,
    gravitee_path: Path | None = None,
    tamarillo_path: Path | None = None,
    piitrace_path: Path | None = None,
    real_clean_path: Path | None = None,
    n_openpii: int = 3500,
    n_nem: int = 5000,
    n_gretel_en: int = 3000,
    n_gravitee: int = 3500,
    n_tamarillo: int = 1500,
    n_piitrace: int = 500,
    n_clean: int = 3000,
    n_real_clean: int = 0,
    n_hard_neg: int = 0,
    n_dev_per_source: int = 150,
    n_cal_per_source: int = 150,
    n_clean_dev: int = 150,
    n_clean_cal: int = 150,
    n_real_clean_dev: int = 150,
    n_real_clean_cal: int = 150,
    n_hard_neg_dev: int = 75,
    n_hard_neg_cal: int = 75,
    max_chars: int = 1400,
    max_per_prefix: int = 25,
    minhash_threshold: float = 0.75,
    seed: int = 20261230,
) -> dict[str, list[dict]]:
    """Build MinHash-deduplicated multi-domain permissive train/dev/cal splits."""
    rng = random.Random(seed)
    exact_seen: set[str] = {text_digest(t) for t in exclude_texts}
    mh = MinHashIndex(threshold=minhash_threshold)
    for t in exclude_texts:
        mh.add(t)

    stats = {"exact_drops": 0, "minhash_drops": 0, "prefix_cap_drops": 0}

    def pull(iterator, need_total: int, prefix_cap: int = max_per_prefix):
        buf: list[dict] = []
        prefixes: Counter[str] = Counter()
        for row in iterator:
            txt = row["text"]
            h = text_digest(txt)
            if h in exact_seen:
                stats["exact_drops"] += 1
                continue
            pk = _prefix_key(txt)
            if prefix_cap > 0 and pk and prefixes[pk] >= prefix_cap:
                stats["prefix_cap_drops"] += 1
                continue
            if mh.matches(txt):
                stats["minhash_drops"] += 1
                continue
            exact_seen.add(h)
            if pk:
                prefixes[pk] += 1
            buf.append(row)
            if len(buf) >= need_total:
                break
        rng.shuffle(buf)
        return buf

    train: list[dict] = []
    dev: list[dict] = []
    cal: list[dict] = []

    def add_source(name: str, iterator, n_tr: int, n_dv: int, n_cl: int, prefix_cap: int = max_per_prefix):
        if n_tr + n_dv + n_cl <= 0:
            return
        rows = pull(iterator, n_tr + n_dv + n_cl, prefix_cap=prefix_cap)
        if len(rows) < n_tr + n_dv + n_cl:
            # Split proportionally if source is smaller than requested target
            n_dv_eff = min(n_dv, max(10, len(rows) // 10))
            n_cl_eff = min(n_cl, max(10, len(rows) // 10))
            n_tr_eff = max(0, len(rows) - n_dv_eff - n_cl_eff)
        else:
            n_tr_eff, n_dv_eff, n_cl_eff = n_tr, n_dv, n_cl
        train.extend(rows[:n_tr_eff])
        dev.extend(rows[n_tr_eff : n_tr_eff + n_dv_eff])
        cal.extend(rows[n_tr_eff + n_dv_eff : n_tr_eff + n_dv_eff + n_cl_eff])
        print(f"  source {name:16s}: train={n_tr_eff} dev={n_dv_eff} cal={n_cl_eff}", flush=True)

    add_source("openpii", iter_openpii(openpii_train_path, max_chars=max_chars), n_openpii, n_dev_per_source, n_cal_per_source)
    add_source("nemotron", iter_nemotron(nem_train_path, max_chars=max_chars, seed=seed), n_nem, n_dev_per_source, n_cal_per_source)
    if gretel_en_path and gretel_en_path.exists() and n_gretel_en > 0:
        add_source("gretel_en", iter_gretel_en(gretel_en_path, max_chars=max_chars, seed=seed), n_gretel_en, n_dev_per_source, n_cal_per_source)
    if gravitee_path and gravitee_path.exists() and n_gravitee > 0:
        # Take balanced slices from kiji + urchade (rich orgs!) + small privy slice
        half_k = n_gravitee // 2
        half_u = (n_gravitee * 2) // 5
        rem_p = max(0, n_gravitee - half_k - half_u)
        add_source(
            "gravitee_kiji",
            iter_gravitee_en(gravitee_path, max_chars=max_chars, seed=seed, allowed_sources=("DataikuNLP/kiji-pii-training-data",)),
            half_k, n_dev_per_source // 2, n_cal_per_source // 2,
        )
        add_source(
            "gravitee_urchade",
            iter_gravitee_en(gravitee_path, max_chars=max_chars, seed=seed + 1, allowed_sources=("urchade/synthetic-pii-ner-mistral-v1",)),
            half_u, n_dev_per_source // 2, n_cal_per_source // 2,
        )
        if rem_p > 0:
            add_source(
                "gravitee_privy",
                iter_gravitee_en(gravitee_path, max_chars=max_chars, seed=seed + 2, allowed_sources=("beki/privy",)),
                rem_p, 25, 25,
            )
    if tamarillo_path and tamarillo_path.exists() and n_tamarillo > 0:
        add_source("tamarillo", iter_tamarillo(tamarillo_path, max_chars=max_chars, seed=seed), n_tamarillo, min(100, n_dev_per_source), min(100, n_cal_per_source), prefix_cap=0)
    if piitrace_path and piitrace_path.exists() and n_piitrace > 0:
        add_source("piitrace", iter_piitrace(piitrace_path, max_chars=max_chars, seed=seed), n_piitrace, min(50, n_dev_per_source), min(50, n_cal_per_source), prefix_cap=0)
    if real_clean_path and real_clean_path.exists() and n_real_clean > 0:
        add_source("real_clean", iter_real_clean(real_clean_path, max_chars=max_chars, seed=seed + 11), n_real_clean, n_real_clean_dev, n_real_clean_cal, prefix_cap=0)

    # Synthetic clean negatives (strictly disjoint from Panels C, G, and H)
    cl_rows = generate_training_clean_negatives(n_clean + n_clean_dev + n_clean_cal, seed=seed + 7)
    train.extend(cl_rows[:n_clean])
    dev.extend(cl_rows[n_clean : n_clean + n_clean_dev])
    cal.extend(cl_rows[n_clean + n_clean_dev :])

    # Operational/dev hard negatives (no dates, times, or IPv4 addresses!)
    if n_hard_neg > 0:
        hn_rows = generate_hard_operational_negatives(n_hard_neg + n_hard_neg_dev + n_hard_neg_cal, seed=seed + 19)
        train.extend(hn_rows[:n_hard_neg])
        dev.extend(hn_rows[n_hard_neg : n_hard_neg + n_hard_neg_dev])
        cal.extend(hn_rows[n_hard_neg + n_hard_neg_dev :])
        print(f"  source {'hard_op_neg':16s}: train={n_hard_neg} dev={n_hard_neg_dev} cal={n_hard_neg_cal}", flush=True)

    rng.shuffle(train)
    rng.shuffle(dev)
    rng.shuffle(cal)

    print(f"Dedup stats against holdouts: {stats}", flush=True)
    for split_name, rows in (("train", train), ("dev", dev), ("cal", cal)):
        c = Counter(r["source"] for r in rows)
        cat_c = Counter(cat for r in rows for _a, _b, cat in r["spans"])
        print(
            f"Split {split_name:5s}: total={len(rows)} org={cat_c['organisation']} person={cat_c['person']} "
            f"cred={cat_c['credential']} crit={sum(cat_c[k] for k in CRITICAL_CATEGORIES)} by_source={dict(c)}",
            flush=True,
        )
    return {"train": train, "dev": dev, "cal": cal}
