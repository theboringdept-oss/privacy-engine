"""United States regional identifiers with SSN/ITIN/ABA routing validation."""

import re

from ..taxonomy import role_of
from ..types import Finding

_SSN = re.compile(r"(?<!\d)(\d{3})-(\d{2})-(\d{4})(?!\d)")
_ITIN = re.compile(r"(?<!\d)(9\d{2})-([7-9]\d)-(\d{4})(?!\d)")
_US_PHONE = re.compile(
    r"(?<![\w@])(?:\+?1[ .\-]?)?\([2-9]\d{2}\)[ .\-]?[2-9]\d{2}[ .\-]\d{4}(?!\d)"
    r"|(?<![\w@])(?:\+?1[ .\-])[2-9]\d{2}[ .\-][2-9]\d{2}[ .\-]\d{4}(?!\d)"
)
_ZIP_PLUS4 = re.compile(r"(?<!\d)\d{5}-\d{4}(?!\d)")
_ABA_CUE = re.compile(
    r"(?i)(?<![\w@])(?:aba|routing)(?:[ _-]?(?:number|no\.?|#|code))?[ \t]*[:=#]?[ \t]*(\d{9})(?!\d)"
)


def valid_ssn(area: str, group: str, serial: str) -> bool:
    a, g, s = int(area), int(group), int(serial)
    if a in (0, 666) or a >= 900:
        return False
    return g != 0 and s != 0


def valid_aba(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit():
        return False
    d = [int(c) for c in digits]
    checksum = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    return checksum % 10 == 0


def united_states(text: str):
    for m in _SSN.finditer(text):
        conf = 0.99 if valid_ssn(m.group(1), m.group(2), m.group(3)) else 0.85
        yield Finding(*m.span(), "national_id", conf, "regional", role_of("national_id"))
    for m in _ITIN.finditer(text):
        yield Finding(*m.span(), "tax_id", 0.96, "regional", role_of("tax_id"))
    for m in _US_PHONE.finditer(text):
        yield Finding(*m.span(), "phone", 0.97, "regional", role_of("phone"))
    for m in _ZIP_PLUS4.finditer(text):
        # Avoid colliding with valid SSNs; ZIP+4 has a 5-4 split so distinct.
        yield Finding(*m.span(), "postal_code", 0.88, "regional", role_of("postal_code"))
    for m in _ABA_CUE.finditer(text):
        digits = m.group(1)
        conf = 0.99 if valid_aba(digits) else 0.85
        yield Finding(*m.span(1), "bank_account", conf, "regional", role_of("bank_account"))
