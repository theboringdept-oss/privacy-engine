"""United Kingdom regional identifiers with NHS mod-11 checksum validation."""

import re

from ..taxonomy import role_of
from ..types import Finding

_NINO = re.compile(
    r"(?<!\w)([A-CEGHJ-PR-TW-Z][A-CEGHJ-NPR-TW-Z])[ \-]?(\d{2})[ \-]?(\d{2})[ \-]?(\d{2})[ \-]?([A-D])(?!\w)",
    re.I,
)
_NINO_INVALID = frozenset(("BG", "GB", "NK", "KN", "TN", "NT", "ZZ"))
_NHS = re.compile(r"(?<!\d)(\d{3})[ \-]?(\d{3})[ \-]?(\d{4})(?!\d)")
_NHS_CUE = re.compile(r"(?i)(?<![\w@])nhs(?:[ _-]?(?:number|no\.?|#|id))?[ \t]*[:=#]?[ \t]*(\d{3}[ \-]?\d{3}[ \-]?\d{4})(?!\d)")
_UK_POSTCODE = re.compile(
    r"(?<!\w)(?:[A-Z]{1,2}\d[A-Z\d]?|GIR)[ ]?\d[ABD-HJLNP-UW-Z]{2}(?!\w)",
    re.I,
)
_UK_PHONE = re.compile(
    r"(?<![\w@])(?:\+44[ .\-]?(?:\(0\)[ .\-]?)?\d{2,4}[ .\-]?\d{3,4}[ .\-]?\d{3,4}"
    r"|07\d{3}[ .\-]?\d{6})(?!\d)"
)


def valid_nhs(digits: str) -> bool:
    if len(digits) != 10 or not digits.isdigit():
        return False
    total = sum(int(digits[i]) * (10 - i) for i in range(9))
    rem = 11 - (total % 11)
    if rem == 11:
        check = 0
    elif rem == 10:
        return False
    else:
        check = rem
    return check == int(digits[9])


def united_kingdom(text: str):
    for m in _NINO.finditer(text):
        if m.group(1).upper() in _NINO_INVALID:
            continue
        yield Finding(*m.span(), "national_id", 0.97, "regional", role_of("national_id"))
    cued_spans = set()
    for m in _NHS_CUE.finditer(text):
        digits = re.sub(r"\D", "", m.group(1))
        conf = 0.99 if valid_nhs(digits) else 0.88
        span = m.span(1)
        cued_spans.add(span)
        yield Finding(*span, "national_id", conf, "regional", role_of("national_id"))
    for m in _NHS.finditer(text):
        span = m.span()
        if span in cued_spans:
            continue
        digits = m.group(1) + m.group(2) + m.group(3)
        # Only emit uncued 10-digit runs if separated AND mod-11 valid, avoiding bare phone/order collisions.
        if (" " in m.group(0) or "-" in m.group(0)) and valid_nhs(digits):
            yield Finding(*span, "national_id", 0.95, "regional", role_of("national_id"))
    for m in _UK_POSTCODE.finditer(text):
        yield Finding(*m.span(), "postal_code", 0.96, "regional", role_of("postal_code"))
    for m in _UK_PHONE.finditer(text):
        yield Finding(*m.span(), "phone", 0.97, "regional", role_of("phone"))
