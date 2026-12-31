"""Singapore regional identifiers with NRIC/FIN mod-11 checksum validation."""

import re

from ..taxonomy import role_of
from ..types import Finding

_NRIC = re.compile(r"(?<!\w)([STFGM])[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?(\d)[ \-]?([A-Z])(?!\w)", re.I)
_UEN = re.compile(r"(?<!\w)(?:\d{8,9}[A-Z]|[STFR]\d\d[A-Z]{2}\d{4}[A-Z])(?!\w)", re.I)
# Require +65/65 prefix or formatted separator (space/dash) so random 8-digit IDs do not collide.
_SG_PHONE = re.compile(
    r"(?<!\w)(?:\+?65[ .\-]?|\(65\)[ .\-]?)[3689]\d{3}[ .\-]?\d{4}(?!\w)"
    r"|(?<!\w)[3689]\d{3}[ \-]\d{4}(?!\w)",
)
_SG_POSTAL = re.compile(r"(?<=Singapore )\d{6}(?!\d)", re.I)

_WEIGHTS = (2, 7, 6, 5, 4, 3, 2)
_CHECK_ST = "JZIHGFEDCBA"
_CHECK_FG = "XWUTRQPNMLK"
_CHECK_M = "XWUTRQPNJLK"


def valid_nric(prefix: str, digits: str, check: str) -> bool:
    p = prefix.upper()
    total = sum(int(d) * w for d, w in zip(digits, _WEIGHTS))
    if p in ("T", "G"):
        total += 4
    elif p == "M":
        total += 3
    idx = total % 11
    if p in ("S", "T"):
        return check.upper() == _CHECK_ST[idx]
    if p in ("F", "G"):
        return check.upper() == _CHECK_FG[idx]
    if p == "M":
        return check.upper() == _CHECK_M[idx]
    return False


def singapore(text: str):
    for m in _NRIC.finditer(text):
        prefix = m.group(1)
        digits = "".join(m.group(i) for i in range(2, 9))
        check = m.group(9)
        conf = 0.99 if valid_nric(prefix, digits, check) else 0.85
        yield Finding(*m.span(), "national_id", conf, "regional", role_of("national_id"))
    for m in _UEN.finditer(text):
        yield Finding(*m.span(), "registration_id", 0.95, "regional", role_of("registration_id"))
    for m in _SG_PHONE.finditer(text):
        yield Finding(*m.span(), "phone", 0.97, "regional", role_of("phone"))
    for m in _SG_POSTAL.finditer(text):
        yield Finding(*m.span(), "postal_code", 0.98, "regional", role_of("postal_code"))
