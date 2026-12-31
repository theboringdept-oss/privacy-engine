"""European Union regional identifiers with ISO 7064 mod-97-10 IBAN validation."""

import re

from ..taxonomy import role_of
from ..types import Finding

_IBAN = re.compile(r"\b([A-Z]{2}\d{2})(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_EU_VAT = re.compile(
    r"(?<!\w)(?:"
    r"DE\d{9}|FR[A-Z0-9]{2}\d{9}|IT\d{11}|ES[A-Z0-9]\d{7}[A-Z0-9]"
    r"|NL\d{9}B\d{2}|BE[01]\d{9}|ATU\d{8}|PL\d{10}|SE\d{12}|IE\d[A-Z0-9]\d{5}[A-Z]{1,2}"
    r")(?!\w)"
)


def valid_iban(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not 15 <= len(s) <= 34 or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    rearranged = s[4:] + s[:4]
    remainder = 0
    for ch in rearranged:
        if ch.isdigit():
            remainder = (remainder * 10 + int(ch)) % 97
        elif "A" <= ch <= "Z":
            val = ord(ch) - 55
            remainder = (remainder * 100 + val) % 97
        else:
            return False
    return remainder == 1


def european_union(text: str):
    for m in _IBAN.finditer(text):
        raw = m.group(0)
        compact = raw.replace(" ", "")
        if not 15 <= len(compact) <= 34:
            continue
        conf = 0.995 if valid_iban(raw) else 0.85
        yield Finding(*m.span(), "bank_account", conf, "regional", role_of("bank_account"))
    for m in _EU_VAT.finditer(text):
        yield Finding(*m.span(), "tax_id", 0.95, "regional", role_of("tax_id"))
