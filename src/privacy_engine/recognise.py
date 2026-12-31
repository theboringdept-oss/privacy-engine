"""Local detection, offset-mapped normalisation, and conflict resolution."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
import re
import unicodedata

from .normalize import MAX_CHARS, NormalizedView, normalize, normalized
from .taxonomy import CATEGORIES, role_of
from .types import Entity, Finding, InvalidPolicy, ProtectionError, Refuse, Source

# Marker text is reserved. No user-provided or provider-invented references.
MARKER = re.compile(r"\[\[\s*pe\s*[:#]|⟦\s*pe\s*[:#]", re.I)
MAX_HITS = 4096

# Linear without length bounds: a local part may only start where the previous
# character cannot belong to a local part, so each run is scanned once.
_LOCAL = r"[\w.!#$%&'*+/=?^`{|}~-]"
_DOMAIN = r"(?:[\w-]+\.)+[\w-]{2,}(?![\w-])"
_EMAIL = r"(?<!" + _LOCAL + r")" + _LOCAL + r"+@" + _DOMAIN
_QUOTED_EMAIL = r"(?<![\w\"])\"[^\"\r\n]{1,128}\"@" + _DOMAIN
_AT_WORD = r"[ \t]+at[ \t]+"
_AT_MARK = r"\s*[(\[{<]\s*at\s*[)\]}>]\s*"
_DOT_WORD = r"(?:\s*[(\[{<]\s*dot\s*[)\]}>]\s*|[ \t]+dot[ \t]+)"
_OBFUSCATED_EMAIL = (
    r"(?<![\w.+-])[\w.+-]+(?:"
    + _AT_MARK + r"[\w-]+(?:(?:" + _DOT_WORD + r"|\.)[\w-]+)+"
    + r"|" + _AT_WORD + r"[\w-]+(?:" + _DOT_WORD + r"[\w-]+)+"
    + r")(?![\w-])"
)
_CARD = r"(?<!\d)\d(?:[ -]?\d){12,18}(?![ -]?\d)"
_ID = r"(?!(?:code|number|no\.?|num|id|identifier|ref|reference|details?|info|information|type|status|required|pending|verified|valid|invalid|unknown|none|is|was|are|be|the|a|an|and|or|to|for|with|from|on|at|in|of)(?![\w./@-]))[a-z\d*#]+(?:[._/@-][a-z\d*#]+){0,6}"
_ACCOUNT = r"(?:[a-z]{0,4}[- ]?)?[0-9x*](?:[.\- ]?[0-9x*]){3,33}(?!\d)"
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = (
    r"(?:\d{1,4}\s*[-./]\s*\d{1,2}\s*[-./]\s*\d{1,4}|\d\d?(?:st|nd|rd|th)?[ \-]"
    + _MONTH
    + r"[, \-]+\d{2,4}|"
    + _MONTH
    + r"[ \-]\d\d?(?:st|nd|rd|th)?[, \-]+\d{2,4})(?!\d)"
)
_TIME = r"(?:[01]?\d|2[0-3])[:.]?[0-5]\d(?:\s?[ap]m)?(?!\d)"
_AMT = r"(?:[A-Z]{3}\s*|[A-Z]{0,2}[$€£¥₹]\s*)?[+\-]?\d{1,12}(?:[ ,]\d{3}){0,3}(?:[.]\d{1,4})?(?: *(?:SGD|USD|EUR|MYR|GBP|INR|AUD))?(?![\d,]\d)"
_TEL = r"\+?\(?\d(?:[ ().\-]{0,3}\d){6,15}(?:\s*(?:ext\.?|x)\s*\d{1,6})?"


def _char_class(pred):
    # Explicit BMP ranges. Python's re has no Unicode property classes.
    out, start = [], None
    for i in range(0x10001):
        hit = i < 0x10000 and pred(chr(i))
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            out.append("\\u%04x" % start + ("-\\u%04x" % (i - 1) if i - 1 > start else ""))
            start = None
    return "[" + "".join(out) + "]"


# Upper and title case letters in Latin, Greek, Cyrillic and other cased scripts.
_UPPER = _char_class(lambda c: c.isupper() or c.istitle())
_PARTICLE = r"(?i:de la|binti|bint|bin|ibn|van|von|der|den|del|della|de|da|di|du|dos|das|al|el|le|la|ben|ter|ten)"
_CAPPED = r"(?>" + _UPPER + r"[\w'’\-]{0,35})"
_LOWER = _char_class(lambda c: c.islower())
# Letters of scripts without case, such as Han, Devanagari, Arabic and Thai.
_UNCASED = _char_class(lambda c: c.isalpha() and not (c.isupper() or c.islower() or c.istitle()))
# After a cue a name may be in any script and any case. Each token is atomic,
# so a failed check never leaves a partial word. Scripts without spaces take
# the letter run up to punctuation or space, capped at 36 code points.
_TOKEN = r"(?>[^\W\d_][\w'’\-]{0,35})"
_LOWER_TOKEN = r"(?>" + _LOWER + r"[\w'’\-]{0,35})"
_UNCASED_TOKEN = r"(?>" + _UNCASED + r"[\w'’\-]{0,35})"
_TITLES = r"(?i:mr|mrs|ms|mx|dr|prof|mdm|madam|miss|sir)"
_HONORIFIC = r"(?:" + _TITLES + r"\.?[ \t]++)"
# A few very common words that follow a cue in ordinary prose.
_NOT_NAME = (
    r"(?!(?i:there|all|team|everyone|everybody|support|us|me|you|him|her|them|the|a|an|and|or|to|"
    r"for|with|from|again|guys|folks|details|detail|info|information|number|id|email|phone|"
    r"address|below|above|if|when|how|what|here|is|was|as|are|be|been|on|at|in|of|via|by|name|names|mr|mrs|ms|mx|dr|prof|mdm|madam|miss|sir)"
    r"(?![\w'’\-]))"
    # "contact no. 9123 4567" is a number label, while "No Doulstous" may be a name.
    r"(?!(?i:no)\.?[ \t]*[:#]?[ \t]*[\d+(])"
)
# Never take the local part of an address or the label of a domain.
_NAME_END = r"(?![\w.'’\-]{0,64}@|\.\w)"
# A capitalised name continues only with capitalised tokens or particles, so
# "Ada Quill wrote back" stops after "Quill". Uncased scripts chain uncased tokens.
_NAME = (
    _NOT_NAME
    + r"(?:" + _CAPPED + r"(?:[ \t]+(?:" + _PARTICLE + r"[ \t]+){0,2}" + _CAPPED + r"){0,4}"
    + r"|" + _UNCASED_TOKEN + r"(?:[ \t]+" + _UNCASED_TOKEN + r"){0,4})"
    + _NAME_END
)
# A lower-case name ("my name is priya raman", "Mr. smith") may continue with any
# tokens. Its separator allows at most three blanks in a row, so the second pass
# over masked text, where the name became blanks, cannot reach the next word.
_SHORT_NAME_SEP = (
    r"(?:[ \t]{0,3}(?:[:=#|]|->| - )[ \t]{0,3}"
    r"|[ \t]{1,3}(?:(?:is|was|as|on|at|of)(?:[ \t]{0,3}[:=#|])?[ \t]{1,3})?)"
)
_SHORT_HONORIFIC = r"(?:" + _TITLES + r"\.?[ \t]{1,3})"
# Continuation stops at common function words, so "priya raman and my dob is"
# ends after "raman".
_LOWER_STOP = (
    r"(?!(?i:and|or|but|my|your|his|her|our|their|is|was|are|the|a|an|with|from|to|at|"
    r"on|in|for|of|me|i|i'm|im|it|this|that|email|phone|mobile|dob|number|address|here)"
    r"(?![\w'’\-]))"
)
_LOWER_NAME = (
    _NOT_NAME + _LOWER_TOKEN + r"(?:[ \t]+" + _LOWER_STOP + _TOKEN + r"){0,4}" + _NAME_END
)
# Remembered name parts never include particles, honorifics or common words.
_NOT_PART = frozenset(
    "de la binti bint bin ibn van von der den del della de da di du dos das al el le la ben ter ten "
    "mr mrs ms mx dr prof mdm madam miss sir the and for with from team all you".split()
)
_FIELD = r"[^\n\r|;\t]{1,174}"
SHORT_CUE = r"\b(?:is|was|as|on|at|for|of|number|no\.?|id|#)\b"
# Possessive blanks keep the separator linear on long runs of spaces, which the
# second pass sees where values were masked. A bare separator needs a blank.
SEP = r"[ \t]*+(?:(?:is|was|as|on|at|of)\b[ \t]*+)?(?:[:=#|]\s*+|(?:->|- )\s*+|(?<=[ \t]))"
_HEX = r"[a-f\d]{1,4}"
# An unlabelled date, time or amount remains a descriptive type only.
_FORMS = (
    ("email", _EMAIL),
    ("email", _QUOTED_EMAIL),
    ("email", _OBFUSCATED_EMAIL),
    ("credit_card", _CARD),
    ("network_address", r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![.\w])"),
    ("network_address", r"(?<!\w)(?:[a-f\d]{2}[:-]){5}[a-f\d]{2}(?!\w)"),
    ("network_address", r"(?<!\w)(?:[a-f\d]{1,4}:){7}[a-f\d]{1,4}(?!\w)"),
    # Compressed IPv6 must contain "::", so times such as 12:30 never match.
    (
        "network_address",
        r"(?<![\w:.])(?:(?:" + _HEX + r":){1,6}(?::" + _HEX + r"){1,6}|(?:" + _HEX + r":){1,7}:"
        r"|::(?:" + _HEX + r":){0,6}" + _HEX + r")(?:%[\w.-]{1,32})?(?![\w:])",
    ),
    ("url", r"(?<![\w@])(?:https?://|www\.)[^\s<>\"|]{2,320}"),
    (
        "phone",
        r"(?<![\w@])(?:\+\d{1,3}[- ]?\(?\d{1,4}\)?[ .\-]?\d{2,5}[ .\-]?\d{3,5}(?:[ -]?\d{1,4})?|(?:\(\d{3}\)[.\- ]?|\d{3}[.\- ])\d{3}[. -]\d{4})(?!\d)",
    ),
    ("national_id", r"(?<!\d)\d{3}-\d\d-\d{4}(?!\d)"),
    ("bank_account", r"\b[A-Z]{2}\d\d(?: ?[A-Z0-9]{4}){3,7}(?: ?[A-Z0-9]{1,3})?\b"),
    ("username", r"(?<![\w@])@[\w.-]{2,50}"),
    ("date", r"(?<!\w)" + _DATE),
    ("date", r"(?<!\w)\d{1,2} [ ]*" + _MONTH + r"(?!\w|[, \-]+\d{2,4})"),
    ("time", r"(?<!\d)(?:[01]?\d|2[0-3]):[0-5]\d(?:[ ]?[ap]m)?(?!\d)"),
    (
        "money",
        r"(?<![\w@])(?:[A-Z]{0,2}[$€£¥₹]|(?:SGD|USD|EUR|MYR|GBP|AUD|INR))\s*[+\-]?\d{1,12}(?:,\d\d\d){0,4}(?:\.\d{1,4})?",
    ),
    # Credentials recognisable without a cue.
    ("credential", r"(?<![\w-])eyJ[\w-]{5,}\.[\w-]{5,}\.[\w-]{5,}"),
    ("credential", r"(?<![\w-])(?-i:(?:AKIA|ASIA)[0-9A-Z]{16})(?![\w-])"),
    ("credential", r"(?<![\w-])(?:sk|pk|rk)-[\w-]{16,}"),
    ("credential", r"(?<![\w-])(?-i:gh[pousr]_[A-Za-z0-9]{20,})"),
    ("credential", r"(?<![\w-])xox[abposr]-[\w-]{10,}"),
    (
        "credential",
        r"-----BEGIN [A-Z ]{0,32}PRIVATE KEY-----(?:[^-]|-(?!----END ))*(?:-----END [A-Z ]{0,32}PRIVATE KEY-----)?",
    ),
)
_FORMS = tuple((k, re.compile(p, re.I)) for k, p in _FORMS)

_CUES = (
    ("date_of_birth", r"(?:date of birth|d\.?o\.?b\.?|birth(?: |-)?date|born(?: on)?+|birthday)", _DATE),
    (
        "salary",
        r"(?:(?:base|gross|net|monthly|annual|basic|personal|staff) )?(?:salary|wages?|take.home pay|pay rate|salaries|payroll|bonus|income|cpf(?: contribution)?)",
        _AMT,
    ),
    (
        "transaction_date",
        r"(?:transaction|payment|booking|transfer|settlement|posting|purchase|settled|paid|remittance)(?: date| day| on)?+",
        _DATE,
    ),
    (
        "document_date",
        r"(?:invoice date|date of (?:issue|invoice)|issued|issue date|document date|dated|receipt date|invoiced|prepared)",
        _DATE,
    ),
    (
        "invoice_amount",
        r"(?:(?:invoice|receipt|billed|order) (?:amount|total|value)|amount (?:payable|due|invoiced|billed)|balance due|total due|sum invoiced|invoiced amount)",
        _AMT,
    ),
    (
        "attendance_time",
        r"(?:(?:session|attendance|shift|class|meeting|event|appointment|work) )?(?:start(?:ed)?|end(?:ed)?|clock[ -]?(?:in|out)|check[ -]?(?:in|out)|begins?|began|finish(?:ed)?|arrival|departure|commenced)(?: time)?+",
        _TIME,
    ),
    (
        "employee_id",
        r"(?:employee|payroll|worker|staff|personnel|student|member|trainee|emp)(?:['’]s)?(?:[ _-]?(?:number|code|no\.?|id|identifier|ref(?:erence)?|num|#))",
        _ID,
    ),
    ("tax_id", r"(?:(?:tax|gst|vat|payer) (?:id|number|identifier)|tin|itin)", _ID),
    (
        "national_id",
        r"(?:national id(?:entity)?|identity card|id card|nric|fin|government id|licen[sc]e|driving licen[sc]e|driver['’]?s licen[sc]e|social security|ssn|work pass|birth certificate|singpass)(?: (?:number|id|no\.?|#))?+",
        _ID,
    ),
    ("passport", r"passport(?: number| no\.?| id)?+", _ID),
    (
        "bank_account",
        r"(?:bank (?:acct|account)|payment account|paynow|account|a/c|acct|beneficiary account|savings account|routing number|iban)(?: (?:no\.?|number|id|#|code))?+",
        _ACCOUNT,
    ),
    (
        "credit_card",
        r"(?<!id )(?:(?:(?:debit|credit|corporate) )?card(?: number| no\.?| #)?+|pan)",
        _ACCOUNT,
    ),
    (
        "credential",
        r"(?:cvc2?|cvv2?|card expiry|exp(?:iry)? date|otp|one.time (?:code|password)|pin|passcode|verification code|security code)",
        r"[\w\d/.-]{2,48}",
    ),
    (
        "credential",
        r"(?:password|passwd|api[ _-]?key|recovery code|access[ _-]?(?:token|key)|client[ _-]?secret|private key|secret[ _-](?:key|code|token|value)|security answer)",
        _FIELD,
    ),
    ("credential", r"bearer", r"[^\s|;]{6,128}"),
    (
        "phone",
        r"(?:telephone|mobile|phone|tel\.?|fax|contact no\.?|contact number|call|text|sms|whatsapp|reach me)(?: (?:no\.?|number|#|at|on))?+",
        _TEL,
    ),
    (
        "username",
        r"(?:username|user name|nickname|login|handle|screen name|social media)",
        r"@?[\w.-]{1,56}",
    ),
    (
        "registration_id",
        r"(?:uen|company (?:number|registration)|business registration)(?: no\.?| number)?+",
        _ID,
    ),
    (
        "account_reference",
        r"(?:customer|member|reference|order|receipt|case|ticket|account|user|invoice|booking|patient|beneficiary|file|client|policy|merchant)(?:[ _-]?(?:number|ref(?:erence)?|id|no\.?|code|#))",
        _ID,
    ),
    (
        "address",
        # Not an email, IP, MAC or web address.
        r"(?<!ip )(?<!mac )(?<!web )(?<!mail )(?<!email )(?<!e-mail )(?<!server )(?<!network )(?<!blocked )"
        r"(?:(?:residential|mailing|home|delivery|billing|street|postal|shipping|permanent) )?(?:address|lives? at|resides? at|deliver to)",
        _FIELD,
    ),
    ("postal_code", r"(?:postal|zip|postcode)(?: code)?+", r"(?=[A-Z0-9 -]*\d)[A-Z0-9][A-Z0-9 -]{2,10}"),
    ("age", r"(?:age|aged)", r"\d{1,3}(?: years?(?: old)?)?"),
    (
        "health",
        r"(?:medical condition|diagnosis|diagnosed with|allergies|disability|patient condition|blood type|insurance details|medical leave reason)",
        _FIELD,
    ),
    (
        "background",
        r"(?:gender|race|religion|marital status|nationality|sexual orientation|union|political affiliation|criminal record)",
        _FIELD,
    ),
    ("job", r"(?:job title|department|job role|occupation)", _FIELD),
    (
        "location",
        r"(?:city|country|location|office location|birthplace|place of birth|hometown|based in|lives? in|gps coordinates|coordinates)",
        _FIELD,
    ),
)
_CUES = tuple(
    (k, re.compile(r"(?<![\w@])(?P<key>" + cue + r")(?!\w)" + SEP + r"(?P<value>" + pat + r")", re.I))
    for k, cue, pat in _CUES
)
# Delimiter-required "secret" cue avoids matching ordinary prose ("secret stressors").
_CUES += (
    (
        "credential",
        re.compile(
            r"(?<![\w@])(?P<key>secret)(?!\w)[ \t]*+[:=#|][ \t]*+(?P<value>" + _FIELD + r")",
            re.I,
        ),
    ),
)
# Short credential cues. The separator allows at most three blanks in a row, so
# the second pass over masked text cannot reach a following word, and a
# connective or bare separator is never the secret itself.
_SHORT_SEP = r"(?:[ \t]{0,3}[:=#|][ \t]{0,3}|[ \t]{1,3}(?:(?:is|was)[ \t]{1,3})?)"
_CUES += (
    (
        "credential",
        re.compile(
            r"(?<![\w@])(?P<key>pw|pwd|pass|token|key|auth)(?!\w)" + _SHORT_SEP
            + r"(?P<value>(?!(?:is|was|as|on|at|of)(?!\S)|[:=#|>-]+(?!\S))[^\s|;]{1,128})",
            re.I,
        ),
    ),
)
_NAME_CUES = (
    (
        "person",
        r"(?:my name(?: is)?|name(?: of (?:employee|staff|member|client|person))?|full name|given name|surname|first name|last name|next of kin|employee name|patient|beneficiary name|prepared by|signed by|attendee|author|applicant|learner|contact person|contact|dear|hi|hello|for the attention of|mr\.?|mrs\.?|ms\.?|mx\.?|dr\.?|prof\.?|mdm\.?)",
    ),
    (
        "organisation",
        r"(?:organisation|organization|company|school|employer|university|clinic|institution|company name|supplier|vendor|works at)",
    ),
)
# An honorific after a cue stays outside the value, so "Ms. Lee" and "Lee"
# share one reference and the whole name is masked.
_NAME_CUES = tuple(
    (
        k,
        re.compile(
            r"(?<![\w@])(?P<key>(?i:" + cue + r"))(?!\w)" + sep + honorific + r"?(?P<value>" + value + r")"
        ),
    )
    for k, cue in _NAME_CUES
    for sep, honorific, value in ((SEP, _HONORIFIC, _NAME), (_SHORT_NAME_SEP, _SHORT_HONORIFIC, _LOWER_NAME))
)
_OTHER = re.compile(
    r"(?i)\b(?:id|ref|identifier|code|number|serial|private|confidential|sensitive|restricted|secret)\b\s*[:#=]\s*(?P<value>[^\n\r|;\t]{1,128})"
)
_LONG = re.compile(r"(?<!\w)[0-9](?:[ \-]?[0-9]){9,}(?!\w)")
# Opaque high-entropy tokens are held unless another finding explains them.
_OPAQUE = re.compile(r"(?<![A-Za-z0-9_+/=-])[A-Za-z0-9_+/=-]{24,}(?![A-Za-z0-9_+/=-])")
# Any token with an inner "@" must be fully explained by a finding.
_AT_TOKEN = re.compile(r"(?<!\S)\S*[^\s@]@[^\s@]\S*")
_EDGE = "\"'()<>[]{}.,;:!?`"
_STRIP = " ,.?!:\n\r\t"


# Narrow English event cue. This heuristic misses other names and can mask
# product names. Rules cannot find uncued names: a name that is not after a cue
# such as "name:", "dear" or "Mr." and not before an event verb such as
# "paid" or "said" is not detected here. Use a model or local terms for that.
_ACTOR = re.compile(
    r"(?<![\w@])(" + _CAPPED + r"(?:[ \t]+(?:" + _PARTICLE + r"[ \t]+){0,2}" + _CAPPED + r"){1,3})"
    r"(?= +(?:paid|signed|called|submitted|wrote|emailed|attended|transferred|sent|requested"
    r"|met|said|told|asked|visited|lives|works|joined|booked|ordered|received)\b)"
)

# Uncued names (0.2.0a2). A heuristic, not a guarantee: a run of capitalised
# tokens is a person when it contains a listed given name, or when a person
# context word ("with", "from", "met" ...) comes right before two or more such
# tokens that are not common place, organisation or product words. Han names
# use common family names followed by a particle. Anything else needs a model.
_CAP_RUN = re.compile(
    r"(?<![\w@'’\-])" + _CAPPED + r"(?:[ \t]+(?:" + _PARTICLE + r"[ \t]+){0,2}" + _CAPPED + r"){0,4}" + _NAME_END
)
_CAP_TOKEN = re.compile(_CAPPED)
_PERSON_BEFORE = re.compile(
    r"(?i:(?<![\w])(?:with|from|by|met|meet|meeting|ask|asked|tell|told|thank|thanks|invite|invited|introduce"
    r"|introduced|ping|pinged|cc|phoned|messaged|hired|interviewed|congratulate|congratulated|contacted"
    r"|according to|spoke to|speak to|talk to|talked to|talking to|on behalf of|married|visit|visited))[ \t]+$"
)
_NOT_PERSON = frozenset("""
monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december new york san los las santa saint st city county state street road avenue
lane drive park square north south east west central upper lower great inc ltd llc plc corp corporation
company co group team teams department dept ministry council committee board office services service support
customer human resources hr finance legal sales marketing operations engineering product research university
college school academy institute hospital clinic centre center bank capital partners holdings international
global national airport station hotel cloud google microsoft amazon apple meta openai slack zoom outlook excel
word windows linux android iphone github privacy engine project the a an of and for my our your this that ai
api app i we you he she they it data security labs systems solutions technologies digital health care
""".split())
_HAN = "\u4e00-\u9fff\u3400-\u4dbf"
_LEADING = frozenset("thanks thank cc with from by met ask tell invite ping congratulations".split())
# Common words that begin with a family-name character are not names.
_HAN_WORDS = frozenset(
    "高兴 方法 方面 方便 方向 方案 方式 马上 马路 高级 高中 高速 高度 金额 金融 金色 金钱 万一 万元 万人 白天 白色 白云 黄金 黄色 周末 周日 周一 周二 周三 周四 周五 "
    "周六 周围 周期 程序 程度 任何 任务 任意 于是 史上 毛病 毛巾 龙头 石油 石头 钱包 钱款 张开 张贴 陈列 向前 向上 向导 林业 江湖 江南 段落 雷达 雷雨 安全 曾经 许多 "
    "许可 何时 何况 罗列 郑重 谢谢 田地 田园 董事 杜绝 叶子 叶片 苏醒 卢布 钟表 钟头 陆地 陆续 汪洋 范围 夏天 夏季 付款 付出 熊猫 黎明 贺卡 顾客 顾问 严格 严重 武器 "
    "莫名 孔雀 汤匙 王国 王子 孙子 胡子 胡说 林子 肖像 余额 余下 丁香 丁点 陶瓷 侯爵 龙门 戴上 朱红".split()
)
_HAN_FAMILY = (
    "王李张刘陈杨黄赵吴周徐孙马朱胡郭何高林罗郑梁谢宋唐许韩冯邓曹彭曾肖田董袁潘于蒋蔡余杜叶程苏魏吕丁任沈"
    "姚卢姜崔钟谭陆汪范金石廖贾夏韦付方白邹孟熊秦邱江尹薛闫段雷侯龙史陶黎贺顾毛郝龚邵万钱严覃武戴莫孔向汤"
    "張劉陳楊黃趙吳鄭謝許韓馮鄧蕭葉蘇呂盧鍾譚陸範賈韋鄒龔萬錢嚴湯"
)
_HAN_NAME = re.compile(
    r"(?:(?<![" + _HAN + r"])|(?<=[和跟给給找叫请請问問被让讓与與向对對]))"
    r"([" + _HAN_FAMILY + r"][" + _HAN + r"]{1,2}?)"
    r"(?=的|说|說|是|在|给|給|和|跟|打|来|來|去|也|都|已|要|先生|女士|小姐|老师|老師|同学|同學|经理|經理|医生|醫生"
    r"|[，,。.!！?？、\s]|$)"
)
_CURRENCY = r"(?:SGD|USD|EUR|MYR|GBP|AUD|INR|JPY|CNY|RMB|HKD|CAD|NZD|CHF|dollars?|euros?|pounds?|rupees?|yuan|ringgit|yen)"
_NUMBER = r"[+\-]?\d{1,12}(?:,\d{3}){0,4}(?:\.\d{1,4})?"
# "500 SGD", "1,200 dollars". The currency follows the number.
_MONEY_AFTER = re.compile(r"(?<![\w.,$€£¥₹])" + _NUMBER + r"[ \t]?" + _CURRENCY + r"(?!\w)", re.I)
# "paid 500", "transferred him 1,200.50". A count, time or date after the number is not an amount.
_MONEY_VERB = re.compile(
    r"(?i)(?<![\w@])(?:paid|pay|pays|paying|transferred|transfer|sent|send|received|receive|owes?|owed|owing"
    r"|charged|refunded|spent|deposited|withdrew|withdrawn|borrowed|lent|loaned|donated|earned|earns|invoiced"
    r"|billed|costs?|worth)(?!\w)"
    r"(?:[ \t]+(?:me|him|her|us|them|you|back|out|over|in|total|about|around|approximately|roughly|only|just"
    r"|the sum of|a total of|an amount of)){0,3}[ \t]+"
    r"(?P<value>(?:[A-Z]{0,2}[$€£¥₹][ \t]?)?" + _NUMBER + r"(?:[ \t]?" + _CURRENCY + r")?)"
    r"(?!\d|,\d|[:/\-]\d|\.\d|[ \t]+\d|[ \t]*(?:%|percent|times?|days?|hours?|hrs?|minutes?|mins?|weeks?|months?|years?"
    r"|people|persons?|items?|pieces?|units?|visits?|calls?|e?mails?|messages?|o'?clock|am|pm|st|nd|rd|th"
    r"|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b)"
)


def _fold(token):
    return "".join(c for c in unicodedata.normalize("NFD", token) if not unicodedata.combining(c)).casefold()


def _uncued_names(text):
    from .names import GIVEN

    for run in _CAP_RUN.finditer(text):
        tokens = list(_CAP_TOKEN.finditer(text, run.start(), run.end()))
        folded = [_fold(t.group().strip("'’-")) for t in tokens]
        start = next((i for i, f in enumerate(folded) if f in GIVEN), None)
        if start is not None:
            yield Finding(tokens[start].start(), run.end(), "person", 0.85, "context", role_of("person"))
            continue
        # "Thanks Kestrel Marlow": a capitalised context word opens the run.
        lead = 0
        while lead < len(tokens) and folded[lead] in _LEADING:
            lead += 1
        rest = folded[lead:]
        if (len(rest) >= 2 and not any(f in _NOT_PERSON for f in rest)
                and (lead or _PERSON_BEFORE.search(text, max(0, run.start() - 24), run.start()))):
            yield Finding(tokens[lead].start(), run.end(), "person", 0.8, "context", role_of("person"))
    for m in _HAN_NAME.finditer(text):
        if text[m.start(1):m.start(1) + 2] not in _HAN_WORDS:
            yield Finding(*m.span(1), "person", 0.8, "context", role_of("person"))


def _amounts(text):
    for m in _MONEY_AFTER.finditer(text):
        yield Finding(*m.span(), "money", 0.95, "form", role_of("money"))
    for m in _MONEY_VERB.finditer(text):
        yield Finding(*m.span("value"), "money", 0.9, "context", role_of("money"))


def luhn(digits):
    """True when a digit string passes the Luhn checksum."""
    total = 0
    for i, c in enumerate(reversed(digits)):
        d = ord(c) - 48
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


_HP_FORM_SKIP = frozenset(("date", "time", "money"))
_HP_CUE_CATS = frozenset((
    "date_of_birth",
    "employee_id",
    "tax_id",
    "national_id",
    "passport",
    "bank_account",
    "credit_card",
    "credential",
    "registration_id",
))


_VERSION_PREFIXES = frozenset((
    "version", "ver", "ver.", "release", "rel", "build", "sdk",
    "python", "rust", "node", "torch", "onnx", "v",
))
_SW_LICENSE_PREFIXES = frozenset((
    "apache", "mit", "bsd", "gnu", "gpl", "lgpl", "mpl",
    "mozilla", "open", "software", "commons", "cc",
))
_SW_VERSION_VAL = re.compile(r"^\d+\.\d+(?:\.\d+)?$")
_IPV4_SIMPLE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def _is_version_prefix(text, start):
    i = start
    while i > 0 and text[i - 1] in " \t:=#":
        i -= 1
    j = i
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] in "_.-"):
        j -= 1
    word = text[j:i].lower()
    if word in _VERSION_PREFIXES:
        return True
    # Handle hyphenated prefixes like "sdk-version"
    tail = word.rsplit("-", 1)[-1]
    return tail in _VERSION_PREFIXES


def _is_software_license_cue(text, key_start, key_end, val_start, val_end):
    key = text[key_start:key_end].strip().lower()
    # Keep driver's / driving licence and non-license national_id cues untouched.
    if not key.startswith("licens") and not key.startswith("licenc"):
        return False
    val = text[val_start:val_end].strip()
    if _SW_VERSION_VAL.match(val):
        return True
    i = key_start
    while i > 0 and text[i - 1] in " \t\n\r":
        i -= 1
    j = i
    while j > 0 and (text[j - 1].isalnum() or text[j - 1] in "_-"):
        j -= 1
    prev_word = text[j:i].lower()
    if prev_word in _SW_LICENSE_PREFIXES:
        return True
    return text[:i].lower().endswith("creative commons")


def _emit_forms(text, forms):
    for category, rule in forms:
        for m in rule.finditer(text):
            a, b = m.span()
            strip = _STRIP.replace(":", "") if category == "network_address" else _STRIP
            while a < b and text[b - 1] in strip:
                b -= 1
            if a < b:
                if category == "network_address" and _IPV4_SIMPLE.match(text[a:b]) and _is_version_prefix(text, a):
                    continue
                confidence = 0.98
                if category == "credit_card":
                    # A failed checksum is still masked as a card, never dropped.
                    digits = "".join(c for c in text[a:b] if c.isdigit())
                    confidence = 0.99 if luhn(digits) else 0.9
                yield Finding(a, b, category, confidence, "form", role_of(category))


def _emit_cues(text, cues):
    for category, rule in cues:
        for m in rule.finditer(text):
            a, b = m.span("value")
            while a < b and text[b - 1] in _STRIP:
                b -= 1
            if a < b:
                ka, kb = m.span("key")
                if category == "national_id" and _is_software_license_cue(text, ka, kb, a, b):
                    continue
                yield Finding(a, b, category, 0.96, "context", role_of(category), related=(ka, kb))


_HP_FORMS = tuple((k, r) for k, r in _FORMS if k not in _HP_FORM_SKIP)
_PROSE_FORMS = tuple((k, r) for k, r in _FORMS if k in _HP_FORM_SKIP)
# Exclude the short ambiguous credential cue (pw/pwd/pass/token/key/auth) from high-precision mode.
_HP_CUES = tuple((k, r) for k, r in _CUES[:-1] if k in _HP_CUE_CATS)
_PROSE_CUES = tuple((k, r) for k, r in _CUES[:-1] if k not in _HP_CUE_CATS) + (_CUES[-1],) + _NAME_CUES


def high_precision_rules(text):
    """Structured forms and unambiguous ID/credential cues suited to pair with neural NER."""
    yield from _emit_forms(text, _HP_FORMS)
    yield from _emit_cues(text, _HP_CUES)


def prose_heuristics(text):
    """Broader name, amount, date/time, and prose cues used in rules-only mode."""
    for actor in _ACTOR.finditer(text):
        yield Finding(*actor.span(1), "person", .88, "context", role_of("person"))
    yield from _uncued_names(text)
    yield from _amounts(text)
    yield from _emit_forms(text, _PROSE_FORMS)
    yield from _emit_cues(text, _PROSE_CUES)


def standard(text):
    yield from high_precision_rules(text)
    yield from prose_heuristics(text)


# Narrower semantic readings can refine an exact generic form. Agreement on the
# characters alone never turns a private reading into a business fact.
REFINES = {
    "credential": {
        "phone", "credit_card", "time", "date", "money", "bank_account", "account_reference", "username",
    },
    "date_of_birth": {"date", "time", "document_date", "transaction_date"},
    "salary": {"money", "currency", "invoice_amount"},
    "employee_id": {"time", "attendance_time", "account_reference"},
    "national_id": {"tax_id", "account_reference"},
    "transaction_date": {"date"},
    "document_date": {"date"},
    "attendance_time": {"time"},
    "invoice_amount": {"money", "currency"},
    "bank_account": {"phone", "credit_card"},
    "credit_card": {"phone"},
    # A whole address field is replaced, so readings inside it never show.
    "address": {"postal_code", "location", "network_address", "email", "url", "phone", "date", "time"},
    "network_address": {"date", "time", "phone", "money"},
    # "@domain" inside a quoted or punctuated address is part of that address.
    "email": {"username"},
}




_ACTION_PRIORITY = {
    "withhold": 4,
    "remove": 3,
    "pseudonymise": 2,
    "generalise": 1,
    "retain": 0,
}


def reconcile(block, source, policy=None):
    a = min(v.start for v in block)
    b = max(v.end for v in block)
    full = [v for v in block if v.start == a and v.end == b]
    kinds = {v.category for v in block}
    if len(kinds) == 1:
        return Entity(a, b, next(iter(kinds)), tuple(block), source)
    winners = {f.category for f in full if kinds - {f.category} <= REFINES.get(f.category, set())}
    if len(winners) == 1:
        return Entity(a, b, next(iter(winners)), tuple(block), source)
    if policy is None or getattr(policy, "conflict_policy", "withhold") != "most_specific":
        return Entity(a, b, "unknown_sensitive", tuple(block), source)
    # Fail-closed invariant: never weaken a withhold or retain category via conflict resolution.
    withhold_kinds = sorted(k for k in kinds if policy.rules.get(k, "withhold") == "withhold")
    if withhold_kinds:
        return Entity(a, b, withhold_kinds[0], tuple(block), source)
    if any(policy.rules.get(k, "withhold") == "retain" for k in kinds):
        return Entity(a, b, "unknown_sensitive", tuple(block), source)
    # Rank by strongest masking action -> highest confidence -> longest span -> lexicographical.
    best = {}
    for f in block:
        span_len = f.end - f.start
        act = policy.rules.get(f.category, "withhold")
        score = (_ACTION_PRIORITY.get(act, 0), f.confidence, span_len, f.category)
        if f.category not in best or score > best[f.category]:
            best[f.category] = score
    label = max(best.items(), key=lambda kv: kv[1])[0]
    return Entity(a, b, label, tuple(block), source)


class Recognisers:
    """Detectors operate only on their local source. No policy, session or network."""

    __slots__ = ("patterns", "extensions", "neural", "detectors", "categories", "regional")

    def __init__(
        self,
        *,
        terms=None,
        categories=(),
        regional=(),
        extensions=(),
        neural=None,
        detectors=(),
    ):
        self.categories = frozenset(CATEGORIES[1:]) | frozenset(categories)
        self.extensions = tuple(extensions)
        self.neural = neural
        self.detectors = tuple(detectors)
        self.regional = tuple(regional)
        for d in self.detectors:
            if not callable(d):
                raise InvalidPolicy("Detector must be callable")
        rules = []
        if terms is not None:
            if type(terms) is not dict:
                raise InvalidPolicy("Expected recogniser dictionary")
            for category, values in terms.items():
                if category not in self.categories or type(values) not in (list, tuple):
                    raise InvalidPolicy("Unregistered term category")
                for s in values:
                    if type(s) is not str or not 1 <= len(s.strip()) <= 128:
                        raise InvalidPolicy("Invalid local term")
                    try:
                        literal = normalized(s.strip())
                    except Refuse:
                        raise InvalidPolicy("Unsupported local term") from None
                    if len(rules) >= 1024:
                        raise InvalidPolicy("Term capacity")
                    rules.append((category, re.compile(r"(?=(" + re.escape(literal) + r"))", re.I)))
        self.patterns = tuple(rules)

    def inspect(self, text, source=Source(), hint=None, *, policy=None):
        try:
            return self._inspect(text, source, hint, policy=policy)
        except Exception:
            pass
        raise ProtectionError("Unable to inspect the source")

    def _inspect(self, text, source, hint=None, previous=(), *, policy=None, include_neural: bool = True):
        view: NormalizedView = normalize(text)
        s = view.text
        if MARKER.search(s):
            raise Refuse("reserved_marker")
        if type(source) is not Source:
            raise Refuse("invalid_source")
        evidence = []
        norm_covered = []  # (start, end) in normalized coords for non-neural findings
        orig_len = len(text)

        def accept_orig(f, override=None):
            if type(f) is not Finding:
                raise Refuse("bad_recogniser")
            f.validate(orig_len)
            if f.category not in self.categories:
                raise Refuse("unregistered_category")
            if len(evidence) >= MAX_HITS:
                raise Refuse("too_many_findings")
            evidence.append(replace(f, source=source, origin=override or f.origin))

        def accept_norm(f, override=None):
            if type(f) is not Finding:
                raise Refuse("bad_recogniser")
            f.validate(len(s))
            if f.category not in self.categories:
                raise Refuse("unregistered_category")
            if len(evidence) >= MAX_HITS:
                raise Refuse("too_many_findings")
            origin = override or f.origin
            oa, ob = view.to_original(f.start, f.end)
            rel = view.to_original(f.related[0], f.related[1]) if f.related is not None else None
            if origin != "neural":
                norm_covered.append((f.start, f.end))
            evidence.append(
                replace(f, start=oa, end=ob, related=rel, source=source, origin=origin)
            )

        if hint is not None:
            if hint not in self.categories:
                raise Refuse("undeclared_type")
            if s.strip():
                accept_orig(Finding(0, orig_len, hint, 1.0, "schema", role_of(hint)))
                norm_covered.append((0, len(s)))

        for k, original in previous:
            if original is None or len(original) < 3:
                continue
            p = 0
            while (p := text.find(original, p)) >= 0:
                accept_orig(Finding(p, p + len(original), k, 1.0, "remembered", role_of(k)))
                if view.is_identity:
                    norm_covered.append((p, p + len(original)))
                else:
                    try:
                        norm_covered.append(view.original_to_norm_span(p, p + len(original)))
                    except Refuse:
                        pass
                p += len(original)

        # A later turn may use part of an earlier name ("Lim" after "Mary Lim").
        parts = set()
        for k, original in previous:
            if original is None or k not in ("person", "organisation"):
                continue
            try:
                pview = normalize(original).text
            except Refuse:
                continue
            for part in pview.split():
                part = part.strip(_EDGE)
                if len(part) >= 3 and part.casefold() not in _NOT_PART:
                    parts.add((k, part))
        for k, part in sorted(parts):
            rule = re.compile(r"(?<![\w@.+-])" + re.escape(part) + r"(?![\w@]|[.+-]\w)", re.I)
            for m in rule.finditer(s):
                accept_norm(Finding(*m.span(), k, 1.0, "remembered", role_of(k)))

        has_neural = (
            self.neural is not None
            or any(getattr(d, "origin", "") == "neural" for d in self.detectors)
        )
        req_mode = getattr(policy, "rule_mode", "auto") if policy is not None else "auto"
        use_hp = req_mode == "high_precision" or (req_mode == "auto" and has_neural)

        if use_hp:
            for f in high_precision_rules(s):
                accept_norm(f)
        else:
            for f in standard(s):
                accept_norm(f)
        for group, origin in ((self.regional, "regional"), (self.extensions, "extension")):
            for rec in group:
                for f in rec(s):
                    accept_norm(f, origin)
        for k, rule in self.patterns:
            for m in rule.finditer(s):
                accept_norm(Finding(*m.span(1), k, 1.0, "term", role_of(k)))
        if include_neural and self.neural is not None and s.strip():
            for f in self.neural(s):
                accept_norm(f, "neural")
        for det in self.detectors:
            det_origin = getattr(det, "origin", "extension")
            if not include_neural and det_origin == "neural":
                continue
            if det_origin not in ("neural", "extension", "regional", "form", "context"):
                det_origin = "extension"
            for f in det(s):
                accept_norm(f, det_origin)

        # In high-precision mode, count neural findings as coverage for _AT_TOKEN
        # so an email detected by the neural model isn't also flagged unknown_sensitive.
        hp_all_covered = []
        if use_hp:
            hp_all_covered = sorted(
                [(pair[0], pair[1]) for pair in norm_covered]
                + [view.original_to_norm_span(f.start, f.end) for f in evidence if f.origin == "neural"],
                key=lambda pair: pair[0],
            )
            hp_starts = [pair[0] for pair in hp_all_covered]
            hp_reach = []
            for _, hi in hp_all_covered:
                hp_reach.append(max(hi, hp_reach[-1]) if hp_reach else hi)

            def hp_covered(a, b):
                idx = bisect_right(hp_starts, a)
                return idx > 0 and hp_reach[idx - 1] >= b

            uncertain_rules = (_AT_TOKEN,)
        else:
            uncertain_rules = (_OTHER, _LONG, _OPAQUE, _AT_TOKEN)

        strong = sorted(norm_covered, key=lambda pair: pair[0])
        starts = [pair[0] for pair in strong]
        reach = []
        for _, hi in strong:
            reach.append(max(hi, reach[-1]) if reach else hi)

        def covered(a, b):
            idx = bisect_right(starts, a)
            return idx > 0 and reach[idx - 1] >= b

        for rule in uncertain_rules:
            for m in rule.finditer(s):
                a, b = m.span("value") if rule is _OTHER else m.span()
                if rule is _OPAQUE:
                    t = s[a:b]
                    if not (re.search(r"[0-9]", t) and re.search(r"[a-z]", t) and re.search(r"[A-Z]", t)):
                        continue
                elif rule is _AT_TOKEN:
                    while a < b and s[a] in _EDGE:
                        a += 1
                    while a < b and s[b - 1] in _EDGE:
                        b -= 1
                    if "@" not in s[a:b]:
                        continue
                if not s[a:b].strip():
                    continue
                if use_hp:
                    if hp_covered(a, b):
                        continue
                elif covered(a, a + 1 if rule is _OTHER else b):
                    continue
                accept_norm(Finding(a, b, "unknown_sensitive", 0.6, "uncertain"))

        result = []
        pending = []
        end = 0
        for f in sorted(evidence, key=lambda z: (z.start, -z.end, z.category, z.origin)):
            if pending and f.start >= end:
                result.append(reconcile(pending, source, policy))
                pending = []
            pending.append(f)
            end = max(end, f.end)
        if pending:
            result.append(reconcile(pending, source, policy))
        return tuple(result)
