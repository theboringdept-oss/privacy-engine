"""Fetch and strictly screen zero-PII real English prose from permissive public sources.

Combines direct IETF RFCs, official open-source documentation fetched directly from
``raw.githubusercontent.com`` (strictly Apache-2.0 / MIT / BSD-3-Clause / PSF-2.0;
zero GitHub API rate-limit calls), and an optional gentle slice from
``HuggingFaceTB/cosmopedia-100k`` (Apache-2.0).

Outputs (gitignored under ``local/``):
  1) ``local/eval/panels/panel_h_fresh_clean.jsonl`` (300 held-out real clean docs:
     disjoint RFCs + unseen ``pallets/flask`` + unseen ``scikit-learn/scikit-learn`` +
     hash-disjoint ``python/cpython`` 3.12 stdlib docs)
  2) ``local/datasets/clean/real_clean_train.jsonl`` (>= 5,000 real clean train docs:
     train-only RFCs + ``rust-lang/book`` + ``fastapi/fastapi`` + ``numpy/numpy`` +
     train-only ``python/cpython`` 3.12 stdlib docs + optional ``cosmopedia-100k``)

Purity filter (prevents real PII from entering clean training or holdout pools):
  1) Length 80..850 chars, strict English ASCII-heavy prose, no URLs/@/emails/code/RST noise.
  2) Zero findings from ``high_precision_rules``.
  3) No explicit calendar dates or clock times (protects date/time recall).
  4) Reject when BOTH ``base-electra-v2-i8`` AND ``base-ettin-32m-i8`` flag a true
     personal/contact/ID category at confidence >= 0.70 (retains technical terms
     where only one model false-alarms).
  5) Exact SHA-256 + deterministic MinHash LSH (threshold=0.75) exclusion against
     Panels A–G (for Panel H) and Panels A–H (for train).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_engine.detectors import load_native_detector
from privacy_engine.recognise import high_precision_rules
from training.data import MinHashIndex, _is_strict_english, text_digest

_DATE_TIME_RE = re.compile(
    r"(?:\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}:\d{2}\b"
    r"|\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
    r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b)",
    re.I,
)
_URL_EMAIL_RE = re.compile(r"(?:https?://|www\.|@|\b[\w.+-]+@[\w-]+\.[\w.-]+\b)", re.I)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_COPYRIGHT_AUTHOR_RE = re.compile(
    r"(?:\bcopyright\b|\bauthor[s]?[':]|\bwritten by\b|\bsubmitted by\b|\binternet-draft\b"
    r"|\bietf trust\b|\bstandards track\b|\bissn:|\bdoi:|\bpage \d+\b|\bfigure \d+\b"
    r"|\btable of contents\b|\bappendix [a-z]\b|\bcontributors?\b|\backnowledgements?\b"
    r"|\brequest for comments\b|\bcategory:\s|\bpublished:\s|\bforeword\b|\bdedication\b"
    r"|\bdear\s+[A-Z]|\bsincerely\b|\bregards,|\bfielding\b|\breschke\b|\bbern(?:ers)?-lee\b"
    r"|\bguido\b|\brossem\b|\bklabnik\b|\bnicols\b|\btiangolo\b|\bram[ií]rez\b)",
    re.I,
)
_STRICT_CATS = frozenset((
    "person", "email", "phone", "address", "national_id", "passport", "tax_id",
    "bank_account", "credit_card", "credential", "date_of_birth", "network_address", "username",
))
_EXISTING_PANELS = (
    "panel_a_indist.jsonl",
    "panel_b_gretel.jsonl",
    "panel_c_clean.jsonl",
    "panel_d_hard.jsonl",
    "panel_e_cee.jsonl",
    "panel_f_agent.jsonl",
    "panel_g_real_clean.jsonl",
)
_UA = {"User-Agent": "privacy-engine-clean-corpus-builder/0.3"}

_TRAIN_RFCS = (9110, 8446, 7519, 6749, 8259, 3986, 6455, 9114, 9111, 8725, 7617)
_HOLDOUT_RFCS = (9293, 9000, 7636, 8628, 9562, 4648, 8414, 7515)

_PY_STDLIB_MODULES = (
    "json", "csv", "sqlite3", "pathlib", "collections", "itertools", "functools",
    "asyncio", "threading", "subprocess", "logging", "unittest", "re", "math",
    "statistics", "decimal", "fractions", "datetime", "hashlib", "hmac", "secrets",
    "urllib.request", "http.client", "email", "zipfile", "tarfile", "gzip", "io",
    "os", "sys", "typing", "dataclasses", "enum", "abc", "contextlib", "argparse",
    "configparser", "struct", "array", "heapq", "bisect", "queue", "concurrent.futures",
    "multiprocessing", "socket", "ssl", "select", "selectors", "shutil", "tempfile",
    "glob", "fnmatch",
)

_FASTAPI_TUTORIAL_PAGES = (
    "index", "first-steps", "path-params", "query-params", "body",
    "query-params-str-validations", "path-params-numeric-validations",
    "body-multiple-params", "body-fields", "body-nested-models",
    "schema-extra-example", "extra-data-types", "cookie-params", "header-params",
    "response-model", "extra-models", "response-status-code", "request-forms",
    "request-files", "handling-errors", "path-operation-configuration", "encoder",
    "body-updates", "dependencies/index", "security/index", "middleware", "cors",
    "background-tasks", "testing", "debugging",
)

_NUMPY_USER_PAGES = (
    "basics", "basics.creation", "basics.indexing", "basics.io.genfromtxt",
    "basics.types", "basics.broadcasting", "basics.copies", "basics.strings",
    "basics.rec", "quickstart", "absolute_beginners", "how-to-io", "misc",
)


def _http_get_text(url: str, timeout: int = 20, retries: int = 2, quiet_404: bool = False) -> str:
    req = urllib.request.Request(url, headers=_UA)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                if not quiet_404:
                    print(f"  WARN 404 {url}", flush=True)
                return ""
            if attempt + 1 >= retries:
                print(f"  WARN GET failed {url}: {exc}", flush=True)
                return ""
            time.sleep(0.8)
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt + 1 >= retries:
                print(f"  WARN GET failed {url}: {exc}", flush=True)
                return ""
            time.sleep(0.8)
    return ""


def _parse_rst_toctree(index_text: str, *, prefix: str = "", limit: int = 28) -> list[str]:
    entries: list[str] = []
    seen: set[str] = set()
    in_toctree = False
    for raw_ln in index_text.splitlines():
        if raw_ln.lstrip().startswith(".. toctree::"):
            in_toctree = True
            continue
        if in_toctree:
            if not raw_ln.strip():
                continue
            if not raw_ln.startswith((" ", "\t")):
                in_toctree = False
                continue
            s = raw_ln.strip()
            if s.startswith(":") or "<http" in s:
                continue
            # Support "Label <path>" form
            if "<" in s and s.endswith(">"):
                s = s[s.rfind("<") + 1 : -1].strip()
            s = s.removesuffix(".rst").strip("/")
            if not s or (prefix and not s.startswith(prefix)):
                continue
            if s not in seen:
                seen.add(s)
                entries.append(s)
                if len(entries) >= limit:
                    break
    return entries


def _clean_md_rst(text: str) -> str:
    text = _CODE_FENCE_RE.sub("\n\n", text)
    if text.startswith("---\n"):
        end_fm = text.find("\n---", 4)
        if end_fm != -1:
            text = text[end_fm + 4 :]
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r":[a-zA-Z0-9_.-]+:`~?([^`<>]+)(?:<[^>]+>)?`", r"\1", text)
    text = text.replace("``", "").replace("`", "").replace("**", "")
    text = re.sub(r"<!--[\s\S]*?-->", " ", text)
    text = re.sub(r"\{\{[^}]+\}\}", " ", text)
    text = re.sub(r"<[^>]{1,80}>", " ", text)
    # Remove Sphinx/MkDocs admonition title prefixes like "/// note"
    text = re.sub(r"^\s*///.*$", "", text, flags=re.M)
    return text


def _extract_prose_paragraphs(raw: str, *, is_rfc: bool = False) -> list[str]:
    if is_rfc:
        m_start = re.search(r"\n1\.\s+Introduction\b", raw)
        if m_start:
            raw = raw[m_start.start() :]
        for stop_pat in (
            r"\n\d+\.\s+References\b",
            r"\n\d+\.\s+Normative References\b",
            r"\nAuthors' Addresses\b",
            r"\nAcknowledgements\b",
            r"\nAppendix A\.",
        ):
            m_end = re.search(stop_pat, raw)
            if m_end and m_end.start() > 1000:
                raw = raw[: m_end.start()]
    else:
        raw = _clean_md_rst(raw)

    out: list[str] = []
    for chunk in re.split(r"\n\s*\n+", raw):
        lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
        if not lines:
            continue
        if is_rfc and any(("[Page " in ln or "RFC " in ln[:20] or ln.startswith(("+--", "|", "0 1 2"))) for ln in lines):
            continue
        if not is_rfc and lines[0].startswith(("..", "#", "|", "-", "*", ">", "::", ">>>", "{", "[", "===", "---", "!!!", "~", "^", "+")):
            continue
        p = re.sub(r"\s+", " ", " ".join(lines)).strip()
        if len(p) < 80 or len(p) > 820:
            continue
        if not p[0].isupper() or p[-1] not in ".?!":
            continue
        if p.count("{") + p.count("}") + p.count(";") > 4:
            continue
        if ".." in p[:6] or "==" in p or "--" in p[:4]:
            continue
        if "versionadded" in p or "versionchanged" in p or "deprecated" in p[:20]:
            continue
        out.append(p)
    return out


def _fetch_rfc_group(name: str, rfcs: tuple[int, ...], max_paras: int, cache_dir: Path, seed: int) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paras: list[str] = []
    seen: set[str] = set()
    for num in rfcs:
        cf = cache_dir / f"rfc{num}.txt"
        if cf.exists():
            txt = cf.read_text(encoding="utf-8", errors="replace")
        else:
            txt = _http_get_text(f"https://www.rfc-editor.org/rfc/rfc{num}.txt", timeout=25)
            if txt:
                cf.write_text(txt, encoding="utf-8")
        if not txt:
            continue
        for p in _extract_prose_paragraphs(txt, is_rfc=True):
            h = text_digest(p)
            if h not in seen:
                seen.add(h)
                paras.append(p)
    random.Random(seed).shuffle(paras)
    out = paras[:max_paras]
    print(f"Gathered {name:20s}: {len(out)} paragraphs (from {len(rfcs)} RFCs, pool={len(paras)})", flush=True)
    return out


def _fetch_raw_group(name: str, urls: list[str], max_paras: int, seed: int, quiet_404: bool = True) -> list[str]:
    paras: list[str] = []
    seen: set[str] = set()
    ok_files = 0
    for url in urls:
        txt = _http_get_text(url, timeout=20, quiet_404=quiet_404)
        if not txt:
            continue
        ok_files += 1
        for p in _extract_prose_paragraphs(txt, is_rfc=False):
            h = text_digest(p)
            if h not in seen:
                seen.add(h)
                paras.append(p)
    random.Random(seed).shuffle(paras)
    out = paras[:max_paras]
    print(f"Gathered {name:20s}: {len(out)} paragraphs (from {ok_files}/{len(urls)} files, pool={len(paras)})", flush=True)
    return out


def _fetch_cosmopedia_gentle(max_paras: int, n_calls: int = 12) -> list[str]:
    paras: list[str] = []
    seen: set[str] = set()
    for idx, off in enumerate(range(0, 90000, 7500)):
        if idx >= n_calls or len(paras) >= max_paras:
            break
        url = f"https://datasets-server.huggingface.co/rows?dataset=HuggingFaceTB/cosmopedia-100k&config=default&split=train&offset={off}&length=100"
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                print(f"  Cosmopedia optional fetch hit 429 at call {idx+1}; stopping gracefully (got {len(paras)})", flush=True)
                break
            continue
        except Exception:
            break
        for item in data.get("rows", []):
            txt = str(item.get("row", {}).get("text", ""))
            for p in _extract_prose_paragraphs(txt, is_rfc=False)[:2]:
                h = text_digest(p)
                if h not in seen:
                    seen.add(h)
                    paras.append(p)
                    if len(paras) >= max_paras:
                        break
        time.sleep(0.35)
    print(f"Gathered {'cosmopedia_clean':20s}: {len(paras)} paragraphs (optional HF slice)", flush=True)
    return paras


def _passes_static(text: str) -> tuple[bool, str]:
    if not (80 <= len(text) <= 850):
        return False, "len"
    if not _is_strict_english(text):
        return False, "lang"
    if _URL_EMAIL_RE.search(text):
        return False, "url_email_at"
    if _COPYRIGHT_AUTHOR_RE.search(text):
        return False, "author_boilerplate"
    if _DATE_TIME_RE.search(text):
        return False, "date_time"
    if sum(1 for c in text if c.isalpha()) < len(text) * 0.65:
        return False, "non_prose"
    if any(high_precision_rules(text)):
        return False, "hp_rule"
    return True, "ok"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--panel-dir", type=Path, default=Path("local/eval/panels"))
    ap.add_argument("--out-panel-h", type=Path, default=Path("local/eval/panels/panel_h_fresh_clean.jsonl"))
    ap.add_argument("--out-train", type=Path, default=Path("local/datasets/clean/real_clean_train.jsonl"))
    ap.add_argument("--cache-dir", type=Path, default=Path("local/datasets/clean/raw_rfcs"))
    ap.add_argument("--electra-dir", type=Path, default=Path("local/models/base-electra-v2-i8"))
    ap.add_argument("--ettin32-dir", type=Path, default=Path("local/models/base-ettin-32m-i8"))
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)

    # 1) Gather strictly disjoint HOLDOUT sources for Panel H (never used in train).
    print("=== Gathering Panel H holdout sources ===", flush=True)
    holdout_sources: dict[str, list[str]] = {}
    holdout_sources["rfc_holdout"] = _fetch_rfc_group("rfc_holdout", _HOLDOUT_RFCS, 600, args.cache_dir, args.seed)

    flask_idx = _http_get_text("https://raw.githubusercontent.com/pallets/flask/main/docs/index.rst", timeout=20)
    flask_entries = _parse_rst_toctree(flask_idx, limit=28)
    flask_urls = [f"https://raw.githubusercontent.com/pallets/flask/main/docs/{e}.rst" for e in flask_entries]
    holdout_sources["flask_docs_holdout"] = _fetch_raw_group("flask_docs_holdout", flask_urls, 600, args.seed + 1)

    sk_modules = (
        "linear_model", "svm", "tree", "ensemble", "clustering", "preprocessing",
        "cross_validation", "metrics", "decomposition", "neighbors", "naive_bayes",
        "neural_networks_supervised", "feature_selection", "compose", "impute",
    )
    sk_urls = [f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/{m}.rst" for m in sk_modules]
    holdout_sources["sklearn_docs_holdout"] = _fetch_raw_group("sklearn_docs_holdout", sk_urls, 600, args.seed + 2)

    # Hash-partition Python 3.12 stdlib docs strictly into holdout (~12 files) vs train (~40 files).
    py_holdout_urls = []
    py_train_urls = []
    for mod in _PY_STDLIB_MODULES:
        u = f"https://raw.githubusercontent.com/python/cpython/3.12/Doc/library/{mod}.rst"
        bucket = int(hashlib.sha256(mod.encode()).hexdigest()[:2], 16)
        if bucket < 64:
            py_holdout_urls.append(u)
        else:
            py_train_urls.append(u)
    holdout_sources["python_holdout"] = _fetch_raw_group("python_holdout", py_holdout_urls, 500, args.seed + 3)

    # 2) Gather TRAIN-ONLY sources (disjoint RFCs, repos, and Python files).
    print("=== Gathering real clean TRAIN sources ===", flush=True)
    train_sources: dict[str, list[str]] = {}
    train_sources["rfc_train"] = _fetch_rfc_group("rfc_train", _TRAIN_RFCS, 2600, args.cache_dir, args.seed + 10)

    rust_summary = _http_get_text("https://raw.githubusercontent.com/rust-lang/book/main/src/SUMMARY.md", timeout=20)
    rust_files = list(dict.fromkeys(re.findall(r"\((ch[0-9a-zA-Z_-]+\.md)\)", rust_summary)))[:48]
    rust_urls = [f"https://raw.githubusercontent.com/rust-lang/book/main/src/{fn}" for fn in rust_files]
    train_sources["rust_book_clean"] = _fetch_raw_group("rust_book_clean", rust_urls, 2600, args.seed + 4)

    fastapi_urls = [f"https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs/tutorial/{p}.md" for p in _FASTAPI_TUTORIAL_PAGES]
    train_sources["fastapi_docs_clean"] = _fetch_raw_group("fastapi_docs_clean", fastapi_urls, 1600, args.seed + 5)

    numpy_urls = [f"https://raw.githubusercontent.com/numpy/numpy/main/doc/source/user/{p}.rst" for p in _NUMPY_USER_PAGES]
    train_sources["numpy_docs_clean"] = _fetch_raw_group("numpy_docs_clean", numpy_urls, 1400, args.seed + 6)

    train_sources["python_docs_clean"] = _fetch_raw_group("python_docs_clean", py_train_urls, 2000, args.seed + 7)

    cosmo = _fetch_cosmopedia_gentle(1200, n_calls=12)
    if cosmo:
        train_sources["cosmopedia_clean"] = cosmo

    # 3) Load existing Panels A–G digests + MinHash index (seeded BEFORE screening Panel H!).
    excl_exact: set[str] = set()
    excl_mh = MinHashIndex(threshold=0.75)
    for fn in _EXISTING_PANELS:
        p = args.panel_dir / fn
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)["text"]
                excl_exact.add(text_digest(t))
                excl_mh.add(t)
    print(f"Loaded {len(excl_exact)} existing Panel A–G digests for exclusion", flush=True)

    # 4) Load dual neural screeners (short-circuit: run ettin-32m only when electra flags!).
    print("Loading dual neural screeners (base-electra-v2-i8 + base-ettin-32m-i8)...", flush=True)
    electra = load_native_detector(args.electra_dir, threads=4)
    ettin32 = load_native_detector(args.ettin32_dir, threads=4)

    def _has_strict_hit(det, text: str) -> bool:
        for f in det(text):
            if f.category in _STRICT_CATS and f.confidence >= 0.70:
                return True
        return False

    drop_stats: Counter[str] = Counter()
    t0 = time.time()

    def _screen(src_map: dict[str, list[str]], quotas: dict[str, int], block_exact: set[str], block_mh: MinHashIndex):
        kept_all: list[dict] = []
        for sname, cands in src_map.items():
            rng.shuffle(cands)
            want = quotas[sname]
            kept = 0
            for txt in cands:
                ok, reason = _passes_static(txt)
                if not ok:
                    drop_stats[f"static_{reason}"] += 1
                    continue
                h = text_digest(txt)
                if h in block_exact:
                    drop_stats["dup_exact"] += 1
                    continue
                if block_mh.matches(txt):
                    drop_stats["dup_minhash"] += 1
                    continue
                if _has_strict_hit(electra, txt) and _has_strict_hit(ettin32, txt):
                    drop_stats["dual_model_pii"] += 1
                    continue
                block_exact.add(h)
                block_mh.add(txt)
                kept_all.append({"text": txt, "spans": [], "source": sname})
                kept += 1
                if kept >= want:
                    break
            print(f"Screened {sname:20s}: kept={kept:4d}/{want:4d} (tried<= {len(cands)}, elapsed {time.time() - t0:.1f}s)", flush=True)
        return kept_all

    # Build Panel H FIRST (300 docs), with block_mh pre-seeded with Panels A–G.
    panel_h_clean = _screen(
        holdout_sources,
        {"rfc_holdout": 80, "flask_docs_holdout": 75, "sklearn_docs_holdout": 75, "python_holdout": 70},
        excl_exact,
        excl_mh,
    )

    # excl_exact & excl_mh now contain ALL Panels A–H — screen real_clean_train directly against them!
    train_quotas = {
        "rfc_train": 1500,
        "rust_book_clean": 1600,
        "fastapi_docs_clean": 1000,
        "numpy_docs_clean": 800,
        "python_docs_clean": 1200,
        "cosmopedia_clean": 1000,
    }
    final_train = _screen(train_sources, train_quotas, excl_exact, excl_mh)
    rng.shuffle(final_train)
    print(f"Drop stats: {dict(drop_stats)}", flush=True)

    args.out_panel_h.parent.mkdir(parents=True, exist_ok=True)
    args.out_panel_h.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in panel_h_clean) + "\n", encoding="utf-8"
    )
    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    args.out_train.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_train) + "\n", encoding="utf-8"
    )
    print(f"Wrote Panel H: {args.out_panel_h} ({len(panel_h_clean)} docs) by_src={dict(Counter(r['source'] for r in panel_h_clean))}", flush=True)
    print(f"Wrote train clean: {args.out_train} ({len(final_train)} docs) by_src={dict(Counter(r['source'] for r in final_train))}", flush=True)


if __name__ == "__main__":
    main()
