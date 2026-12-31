"""Pluggable detector protocol and lazy-loaded third-party adapters."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Protocol, runtime_checkable

from ..taxonomy import CATEGORIES, role_of
from ..types import Finding
from .native import ModelUnavailable

_VALID_CATEGORIES = frozenset(CATEGORIES[1:])

# Common label mappings from public PII ecosystems -> privacy_engine CATEGORIES.
DEFAULT_LABEL_MAP: dict[str, str] = {
    # Generic / OpenMed / Gravitee / Ai4Privacy / Nemotron
    "PERSON": "person",
    "PER": "person",
    "FIRSTNAME": "person",
    "FIRST_NAME": "person",
    "LASTNAME": "person",
    "LAST_NAME": "person",
    "GIVENNAME": "person",
    "SURNAME": "person",
    "NAME": "person",
    "FULLNAME": "person",
    "FULL_NAME": "person",
    "ORG": "organisation",
    "ORGANIZATION": "organisation",
    "ORGANISATION": "organisation",
    "COMPANY": "organisation",
    "COMPANYNAME": "organisation",
    "COMPANY_NAME": "organisation",
    "EMAIL": "email",
    "EMAIL_ADDRESS": "email",
    "PHONE": "phone",
    "PHONE_NUMBER": "phone",
    "PHONENUMBER": "phone",
    "FAX": "phone",
    "FAX_NUMBER": "phone",
    "ADDRESS": "address",
    "STREET": "address",
    "STREET_ADDRESS": "address",
    "STREETADDRESS": "address",
    "LOCATION": "location",
    "LOC": "location",
    "GPE": "location",
    "CITY": "location",
    "STATE": "location",
    "COUNTRY": "location",
    "POSTCODE": "postal_code",
    "POSTAL_CODE": "postal_code",
    "ZIPCODE": "postal_code",
    "ZIP_CODE": "postal_code",
    "SSN": "national_id",
    "US_SSN": "national_id",
    "NATIONAL_ID": "national_id",
    "DRIVER_LICENSE": "national_id",
    "DRIVERS_LICENSE": "national_id",
    "US_DRIVER_LICENSE": "national_id",
    "ID_CARD": "national_id",
    "PASSPORT": "passport",
    "US_PASSPORT": "passport",
    "PASSPORT_NUMBER": "passport",
    "TAX_ID": "tax_id",
    "TAX_NUMBER": "tax_id",
    "US_ITIN": "tax_id",
    "TIN": "tax_id",
    "EMPLOYEE_ID": "employee_id",
    "ACCOUNT_NUMBER": "account_reference",
    "ACCOUNTNUMBER": "account_reference",
    "CUSTOMER_ID": "account_reference",
    "BANK_ACCOUNT": "bank_account",
    "IBAN": "bank_account",
    "IBAN_CODE": "bank_account",
    "US_BANK_NUMBER": "bank_account",
    "BIC": "bank_account",
    "SWIFT": "bank_account",
    "ROUTING_NUMBER": "bank_account",
    "CREDIT_CARD": "credit_card",
    "CREDITCARDNUMBER": "credit_card",
    "CC": "credit_card",
    "PASSWORD": "credential",
    "PIN": "credential",
    "API_KEY": "credential",
    "TOKEN": "credential",
    "SECRET": "credential",
    "CVV": "credential",
    "USERNAME": "username",
    "USER_NAME": "username",
    "IP": "network_address",
    "IP_ADDRESS": "network_address",
    "IPV4": "network_address",
    "IPV6": "network_address",
    "MAC": "network_address",
    "MAC_ADDRESS": "network_address",
    "URL": "url",
    "WEBSITE": "url",
    "DOB": "date_of_birth",
    "DATE_OF_BIRTH": "date_of_birth",
    "DATEOFBIRTH": "date_of_birth",
    "SALARY": "salary",
    "JOB": "job",
    "JOB_TITLE": "job",
    "JOBTITLE": "job",
    "OCCUPATION": "job",
    "MEDICAL_RECORD": "health",
    "HEALTH": "health",
    "DISEASE": "health",
    "AGE": "age",
    "DATE": "date",
    "DATE_TIME": "date",
    "TIME": "time",
    "MONEY": "money",
    "AMOUNT": "money",
    "CURRENCY": "currency",
    "NRP": "background",
    "NATIONALITY": "background",
    "GENDER": "background",
    "RACE": "background",
    "RELIGION": "background",
}


def _strip_bio(label: str) -> str:
    if len(label) > 2 and label[1] == "-" and label[0] in ("B", "I", "E", "S", "L", "U"):
        return label[2:]
    return label


def _map_label(raw: str, label_map: Mapping[str, str], unmapped: str | None) -> str | None:
    cleaned = _strip_bio(raw.strip()).upper().replace("-", "_").replace(" ", "_")
    if cleaned in ("O", "OUTSIDE", "NONE", ""):
        return None
    if cleaned in label_map:
        return label_map[cleaned]
    lower = cleaned.lower()
    if lower in _VALID_CATEGORIES:
        return lower
    return unmapped


def _clamp_finding(
    start: int,
    end: int,
    category: str,
    confidence: float,
    text_len: int,
    origin: str,
) -> Finding | None:
    a = max(0, int(start))
    b = min(text_len, int(end))
    if a >= b:
        return None
    conf = min(1.0, max(0.0, float(confidence)))
    return Finding(a, b, category, conf, origin, role_of(category))


@runtime_checkable
class Detector(Protocol):
    """Protocol implemented by all pluggable local detectors."""

    name: str

    def __call__(self, text: str) -> Iterable[Finding]: ...


class CallableDetector:
    """Wrap any local Python function ``(text: str) -> Iterable[Finding]``."""

    origin = "extension"

    def __init__(self, name: str, fn: Callable[[str], Iterable[Finding]]):
        if not isinstance(name, str) or not name.strip() or not callable(fn):
            raise ValueError("CallableDetector requires a non-empty name and callable")
        self.name = name
        self._fn = fn

    def __call__(self, text: str) -> list[Finding]:
        return list(self._fn(text))


class HuggingFaceTokenDetector:
    """Lazy-loaded adapter for HuggingFace token-classification pipelines.

    Example models: ``OpenMed/privacy-filter-nemotron-v2``,
    ``gravitee-io/bert-small-pii-detection``.
    """

    origin = "neural"

    def __init__(
        self,
        model_id: str,
        *,
        label_map: Mapping[str, str] | None = None,
        min_score: float = 0.5,
        aggregation_strategy: str = "simple",
        device: int | str = "cpu",
        unmapped: str | None = "unknown_sensitive",
        chunk_chars: int = 1600,
        chunk_overlap: int = 160,
        local_files_only: bool = True,
        pipeline_fn=None,
    ):
        self.name = f"hf:{model_id}"
        self._label_map = {**DEFAULT_LABEL_MAP, **(label_map or {})}
        self._min_score = float(min_score)
        self._unmapped = unmapped
        self._chunk_chars = int(chunk_chars)
        self._chunk_overlap = int(chunk_overlap)
        if pipeline_fn is not None:
            self._pipe = pipeline_fn
            return
        try:
            from transformers import pipeline
        except ImportError:
            raise ModelUnavailable(
                "HuggingFace adapter requires transformers and torch. "
                "Install with: pip install privacy-engine[hf]"
            ) from None
        try:
            self._pipe = pipeline(
                "token-classification",
                model=model_id,
                aggregation_strategy=aggregation_strategy,
                device=-1 if device == "cpu" else device,
                model_kwargs={"local_files_only": local_files_only},
            )
        except Exception as exc:
            raise ModelUnavailable(f"Failed to load HuggingFace detector {model_id!r}") from exc

    def _chunks(self, text: str):
        n = len(text)
        if n <= self._chunk_chars:
            yield 0, text
            return
        step = max(1, self._chunk_chars - self._chunk_overlap)
        pos = 0
        while pos < n:
            yield pos, text[pos : pos + self._chunk_chars]
            if pos + self._chunk_chars >= n:
                break
            pos += step

    def __call__(self, text: str) -> list[Finding]:
        if not text.strip():
            return []
        findings: list[Finding] = []
        seen: set[tuple[int, int, str]] = set()
        n = len(text)
        for offset, chunk in self._chunks(text):
            for ent in self._pipe(chunk):
                score = float(ent.get("score", 0.0))
                if score < self._min_score:
                    continue
                raw_label = ent.get("entity_group") or ent.get("entity") or ""
                cat = _map_label(str(raw_label), self._label_map, self._unmapped)
                if cat is None:
                    continue
                f = _clamp_finding(
                    offset + int(ent["start"]),
                    offset + int(ent["end"]),
                    cat,
                    score,
                    n,
                    self.origin,
                )
                if f is None:
                    continue
                key = (f.start, f.end, f.category)
                if key not in seen:
                    seen.add(key)
                    findings.append(f)
        return findings


class GlinerDetector:
    """Lazy-loaded adapter for GLiNER / GLiNER2 zero-shot span models."""

    origin = "neural"

    def __init__(
        self,
        model_id: str,
        *,
        labels: Iterable[str] | None = None,
        label_map: Mapping[str, str] | None = None,
        threshold: float = 0.5,
        unmapped: str | None = "unknown_sensitive",
        local_files_only: bool = True,
        model=None,
    ):
        self.name = f"gliner:{model_id}"
        self._label_map = {**DEFAULT_LABEL_MAP, **(label_map or {})}
        self._threshold = float(threshold)
        self._unmapped = unmapped
        self._labels = list(
            labels
            if labels is not None
            else (
                "person",
                "organisation",
                "email",
                "phone",
                "address",
                "date of birth",
                "bank account",
                "credit card",
                "passport",
                "national id",
                "tax id",
                "salary",
                "medical condition",
            )
        )
        if model is not None:
            self._model = model
            return
        try:
            from gliner import GLiNER
        except ImportError:
            raise ModelUnavailable(
                "GLiNER adapter requires gliner. Install with: pip install privacy-engine[gliner]"
            ) from None
        try:
            self._model = GLiNER.from_pretrained(model_id, local_files_only=local_files_only)
        except Exception as exc:
            raise ModelUnavailable(f"Failed to load GLiNER detector {model_id!r}") from exc

    def __call__(self, text: str) -> list[Finding]:
        if not text.strip():
            return []
        n = len(text)
        findings: list[Finding] = []
        for ent in self._model.predict_entities(text, self._labels, threshold=self._threshold):
            cat = _map_label(str(ent.get("label", "")), self._label_map, self._unmapped)
            if cat is None:
                continue
            f = _clamp_finding(
                int(ent["start"]),
                int(ent["end"]),
                cat,
                float(ent.get("score", 0.0)),
                n,
                self.origin,
            )
            if f is not None:
                findings.append(f)
        return findings


class PresidioDetector:
    """Lazy-loaded adapter for Microsoft Presidio ``AnalyzerEngine``."""

    origin = "extension"

    def __init__(
        self,
        *,
        language: str = "en",
        entities: list[str] | None = None,
        label_map: Mapping[str, str] | None = None,
        score_threshold: float = 0.4,
        unmapped: str | None = "unknown_sensitive",
        analyzer=None,
    ):
        self.name = f"presidio:{language}"
        self._language = language
        self._entities = entities
        self._label_map = {**DEFAULT_LABEL_MAP, **(label_map or {})}
        self._score_threshold = float(score_threshold)
        self._unmapped = unmapped
        if analyzer is not None:
            self._analyzer = analyzer
            return
        try:
            from presidio_analyzer import AnalyzerEngine
        except ImportError:
            raise ModelUnavailable(
                "Presidio adapter requires presidio-analyzer. "
                "Install with: pip install privacy-engine[presidio]"
            ) from None
        try:
            self._analyzer = AnalyzerEngine()
        except Exception as exc:
            raise ModelUnavailable("Failed to initialise Presidio AnalyzerEngine") from exc

    def __call__(self, text: str) -> list[Finding]:
        if not text.strip():
            return []
        n = len(text)
        results = self._analyzer.analyze(
            text=text,
            language=self._language,
            entities=self._entities,
            score_threshold=self._score_threshold,
        )
        findings: list[Finding] = []
        for res in results:
            cat = _map_label(str(res.entity_type), self._label_map, self._unmapped)
            if cat is None:
                continue
            f = _clamp_finding(
                int(res.start),
                int(res.end),
                cat,
                float(res.score),
                n,
                self.origin,
            )
            if f is not None:
                findings.append(f)
        return findings
