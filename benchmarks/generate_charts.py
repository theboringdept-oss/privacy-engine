#!/usr/bin/env python3
"""Generate publication-grade SVG visuals for Privacy Engine docs from saved eval JSONs.

Pure Python standard library (zero external dependencies). Reads real measured
outputs under ``local/eval/`` and writes crisp, light-card-framed SVGs under
``oss/docs/assets/`` so they render clearly on both GitHub Light and Dark themes.
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
EVAL_DIR = REPO_ROOT / "local" / "eval"
OUT_DIR = ROOT / "docs" / "assets"

FONT = 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace'


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_open(w: int, h: int, title: str, desc: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{_esc(title)}">',
        f'  <title>{_esc(title)}</title>',
        f'  <desc>{_esc(desc)}</desc>',
        '  <defs>',
        '    <filter id="card-shadow" x="-4%" y="-6%" width="108%" height="116%">',
        '      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.06"/>',
        '    </filter>',
        '    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '      <path d="M 1 1 L 9 5 L 1 9 z" fill="#0d9488"/>',
        '    </marker>',
        '    <marker id="arrow-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '      <path d="M 1 1 L 9 5 L 1 9 z" fill="#64748b"/>',
        '    </marker>',
        '    <marker id="arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">',
        '      <path d="M 1 1 L 9 5 L 1 9 z" fill="#b45309"/>',
        '    </marker>',
        '  </defs>',
        f'  <rect x="0.75" y="0.75" width="{w - 1.5}" height="{h - 1.5}" rx="18" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
    ]


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 13,
    fill: str = "#0f172a",
    weight: str = "400",
    anchor: str = "start",
    family: str = FONT,
) -> str:
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-family="{_esc(family)}" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">'
        f'{_esc(content)}</text>'
    )


def _multiline(
    x: float,
    y: float,
    lines: list[str],
    *,
    line_h: float = 17,
    size: float = 12,
    fill: str = "#334155",
    weight: str = "400",
    anchor: str = "start",
    family: str = FONT,
) -> list[str]:
    return [
        _text(x, y + i * line_h, ln, size=size, fill=fill, weight=weight, anchor=anchor, family=family)
        for i, ln in enumerate(lines)
    ]


def build_architecture_svg() -> str:
    w, h = 1120, 588
    parts = _svg_open(
        w,
        h,
        "How Privacy Engine Protects Your AI App",
        "Architecture diagram showing Layer 1 local PII filtering, safe placeholders, fail-closed double-check, streaming local restore, and optional Layer 2 multi-call disclosure budget ledger.",
    )
    parts.append(_text(36, 44, "How Privacy Engine Protects Your AI App", size=24, weight="700", fill="#0f172a"))
    parts.append(
        _text(
            36,
            68,
            "Detection runs locally on your CPU — detected names, emails, cards, and secrets are masked before sending.",
            size=14,
            fill="#475569",
        )
    )

    # Layer 1 container
    parts.append('  <rect x="28" y="90" width="1064" height="314" rx="16" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <rect x="46" y="106" width="338" height="24" rx="12" fill="#0f766e"/>')
    parts.append(_text(215, 122, "LAYER 1  ·  LOCAL FILTER & SAFE RESTORE", size=11, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(_text(1070, 122, "Zero external calls · Zero PyTorch needed for ONNX INT8", size=11.5, fill="#64748b", anchor="end"))

    # Helper for a clean card
    def card(x: float, y: float, cw: float, ch: float, title: str, lines: list[str], *, fill="#ffffff", stroke="#cbd5e1", accent="#0d9488", dash=False, title_fill="#0f172a", mono_idx: set[int] | None = None):
        dash_attr = ' stroke-dasharray="6,4"' if dash else ""
        parts.append(
            f'  <rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="12" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="1.4"{dash_attr} filter="url(#card-shadow)"/>'
        )
        if accent:
            parts.append(f'  <rect x="{x + 12}" y="{y}" width="{cw - 24}" height="4" rx="2" fill="{accent}"/>')
        parts.append(_text(x + 16, y + 27, title, size=13, weight="700", fill=title_fill))
        for i, ln in enumerate(lines):
            fam = MONO if (mono_idx and i in mono_idx) else FONT
            sz = 10.7 if fam == MONO else 11.7
            col = "#0f766e" if fam == MONO else "#475569"
            parts.append(_text(x + 16, y + 48 + i * 16.5, ln, size=sz, fill=col, family=fam))

    # Row 1: Outbound flow (left -> right)
    ry1, rh1 = 144, 108
    card(
        48, ry1, 224, rh1,
        "Your App Input",
        ["Text, chat, JSON, or RAG:", '"Email Alice Tan at', 'alice@acme.com · Card', '4111-1111-..."'],
        fill="#ffffff", stroke="#94a3b8", accent="#475569", mono_idx={1, 2, 3},
    )
    card(
        304, ry1, 198, rh1,
        "1. Clean Text",
        ["Fixes disguised look-alike", "letters, accents, & hidden", "characters while keeping", "exact original positions."],
        fill="#ffffff", stroke="#cbd5e1", accent="#0d9488",
    )
    card(
        534, ry1, 250, rh1,
        "2. Exact Rules + CPU AI",
        ["Checksums catch IDs, cards &", "API keys. Tiny ONNX model", "catches names, orgs & places", "in 2–25 ms on a single CPU."],
        fill="#f0fdfa", stroke="#5eead4", accent="#0d9488",
    )
    card(
        816, ry1, 256, rh1,
        "3. Tokens + Safety Check",
        ["Swaps secrets for random", "[[pe:person:a1b2]] tokens.", "Re-scans final text; blocks", "send if residual PII is caught."],
        fill="#ffffff", stroke="#cbd5e1", accent="#0d9488", mono_idx={1},
    )

    # Row 1 arrows
    for ax1, ax2 in ((272, 302), (502, 532), (784, 814)):
        parts.append(f'  <line x1="{ax1}" y1="{ry1 + rh1 / 2}" x2="{ax2}" y2="{ry1 + rh1 / 2}" stroke="#0d9488" stroke-width="2" marker-end="url(#arrow-teal)"/>')

    # Vertical arrow from 3 down to External LLM
    parts.append('  <line x1="944" y1="252" x2="944" y2="281" stroke="#0d9488" stroke-width="2" marker-end="url(#arrow-teal)"/>')
    parts.append(_text(956, 270, "masked only", size=10.5, weight="600", fill="#0f766e"))

    # Dashed private vault bridge between card 3 and card 4 (Restore)
    parts.append('  <path d="M 852 252 L 852 268 L 574 268 L 574 281" fill="none" stroke="#64748b" stroke-width="1.3" stroke-dasharray="4,3" marker-end="url(#arrow-slate)"/>')
    parts.append('  <rect x="615" y="256" width="194" height="22" rx="11" fill="#e2e8f0"/>')
    parts.append(_text(712, 270.5, "Private local vault (RAM only)", size=10.5, weight="600", fill="#334155", anchor="middle"))

    # Row 2: Return flow (right -> left)
    ry2, rh2 = 284, 102
    card(
        816, ry2, 256, rh2,
        "External LLM / API / Tool",
        ["Receives placeholders for", "detected PII instead of raw", "values (96–97% caught in", "evals; replies with tokens)."],
        fill="#f1f5f9", stroke="#64748b", accent=None, dash=True, title_fill="#334155",
    )
    card(
        366, ry2, 412, rh2,
        "4. Live Local Restore (Streaming-Safe)",
        ["Buffers split [[pe:...]] tokens across streaming chunks,", "swaps valid tokens back to real values from this chat's vault,", "and masks any brand-new PII the LLM tries to emit."],
        fill="#f0fdfa", stroke="#5eead4", accent="#0d9488",
    )
    card(
        48, ry2, 280, rh2,
        "Safe Reply to Your User",
        ['"I sent the note to Alice Tan', 'at alice@acme.com."', "Vault clears when chat closes."],
        fill="#ecfdf5", stroke="#34d399", accent="#059669", title_fill="#065f46", mono_idx={0, 1},
    )

    # Row 2 arrows (right -> left)
    parts.append(f'  <line x1="816" y1="{ry2 + rh2 / 2}" x2="780" y2="{ry2 + rh2 / 2}" stroke="#64748b" stroke-width="2" marker-end="url(#arrow-slate)"/>')
    parts.append(f'  <line x1="366" y1="{ry2 + rh2 / 2}" x2="330" y2="{ry2 + rh2 / 2}" stroke="#0d9488" stroke-width="2" marker-end="url(#arrow-teal)"/>')

    # Layer 2 container (optional cumulative budget)
    parts.append('  <rect x="28" y="422" width="1064" height="122" rx="16" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.3"/>')
    parts.append('  <rect x="46" y="436" width="388" height="24" rx="12" fill="#b45309"/>')
    parts.append(_text(240, 452, "LAYER 2 (OPTIONAL)  ·  MULTI-CALL LEAK STOPPER", size=11, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(_text(1070, 452, "ActionBudgetGate & Gateway · Crash-safe SQLite ledger", size=11.5, fill="#92400e", anchor="end"))

    l2y, l2h = 472, 58
    l2_boxes = [
        (48, 326, "Separate Chats, Agents & APIs", "Call 1: job title · Call 2: hire date · Call 3: branch"),
        (414, 326, "Shared Audience Ledger (SQLite)", "Counts what each shared team/vendor already saw"),
        (780, 292, "Allow or Block Before Send", "Stops combined facts re-identifying 1 person"),
    ]
    for bx, bw, bt, bl in l2_boxes:
        parts.append(f'  <rect x="{bx}" y="{l2y}" width="{bw}" height="{l2h}" rx="10" fill="#ffffff" stroke="#fbbf24" stroke-width="1.2"/>')
        parts.append(_text(bx + 14, l2y + 23, bt, size=12.5, weight="700", fill="#78350f"))
        parts.append(_text(bx + 14, l2y + 42, bl, size=11.2, fill="#92400e"))
    parts.append(f'  <line x1="374" y1="{l2y + l2h / 2}" x2="412" y2="{l2y + l2h / 2}" stroke="#b45309" stroke-width="1.8" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <line x1="740" y1="{l2y + l2h / 2}" x2="778" y2="{l2y + l2h / 2}" stroke="#b45309" stroke-width="1.8" marker-end="url(#arrow-amber)"/>')

    # Footer guarantee line
    parts.append(
        _text(
            560,
            567,
            "Fail-closed by default: missing models, mismatched SHA-256 hashes, or detected residual PII block outbound send instead of silently passing raw data.",
            size=11.8,
            weight="500",
            fill="#475569",
            anchor="middle",
        )
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_pareto_svg(p5: list[dict], p55_rust: list[dict], m3max: dict | None = None) -> str:
    by_p5 = {r["name"]: r for r in p5}
    by_r = {r["name"]: r for r in p55_rust}
    by_m3 = {r["name"]: r for r in (m3max or {}).get("systems", [])}

    # Points: (label, sublabel, x_ms, y_pct, rss_mb, group, label_x, label_y, anchor)
    # group: "ours" | "comp" | "nc" (non-commercial CC BY-NC 4.0)
    w, h = 1140, 668
    px0, py0, pw, ph = 84, 102, 1004, 434
    x_min, x_max = 1.4, 2400.0
    y_min, y_max = 47.0, 104.5

    def sx(ms: float) -> float:
        return px0 + (math.log10(ms) - math.log10(x_min)) / (math.log10(x_max) - math.log10(x_min)) * pw

    def sy(pct: float) -> float:
        return py0 + (y_max - pct) / (y_max - y_min) * ph

    def sr(rss: float) -> float:
        return max(5.8, min(21.0, 0.31 * math.sqrt(rss)))

    points = [
        # Ours (Option A, standalone Rust CLI, Xeon)
        (
            "Privacy Engine nano (3.5M)",
            "4 MB · Rust / INT8",
            by_r["rust-nano-v4-i8"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_r["rust-nano-v4-i8"]["macro"]["pii_span_cov_rel"] * 100,
            by_r["rust-nano-v4-i8"]["peak_rss_mb"],
            "ours", 102, sy(85.0), "start",
        ),
        (
            "Privacy Engine base (17M · Default)",
            "60 MB · Rust / INT8",
            by_r["rust-base-ettin-17m-v3-i8"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_r["rust-base-ettin-17m-v3-i8"]["macro"]["pii_span_cov_rel"] * 100,
            by_r["rust-base-ettin-17m-v3-i8"]["peak_rss_mb"],
            "ours", 336, sy(101.8), "end",
        ),
        (
            "Privacy Engine mini (14M)",
            "14 MB · Rust / INT8",
            by_r["rust-base-electra-v3-i8"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_r["rust-base-electra-v3-i8"]["macro"]["pii_span_cov_rel"] * 100,
            by_r["rust-base-electra-v3-i8"]["peak_rss_mb"],
            "ours", 408, sy(92.0), "middle",
        ),
        (
            "Privacy Engine pro (32M)",
            "102 MB · Rust / INT8",
            by_r["rust-base-ettin-32m-v2-i8"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_r["rust-base-ettin-32m-v2-i8"]["macro"]["pii_span_cov_rel"] * 100,
            by_r["rust-base-ettin-32m-v2-i8"]["peak_rss_mb"],
            "ours", 364, sy(101.8), "start",
        ),
        # Linux Xeon competitors
        (
            "Microsoft Presidio",
            "spaCy lg · 1.1 GB RAM",
            by_p5["presidio-lg"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["presidio-lg"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["presidio-lg"]["peak_rss_mb"],
            "comp", 448, sy(68.0), "middle",
        ),
        (
            "Gravitee BERT-Small*",
            "ONNX INT8 · 150 MB RAM",
            by_p5["gravitee-bert-small-i8"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["gravitee-bert-small-i8"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["gravitee-bert-small-i8"]["peak_rss_mb"],
            "comp", 494, sy(81.0), "middle",
        ),
        (
            "Isotonic DistilBERT v2",
            "PyTorch 1t · CC BY-NC",
            by_p5["isotonic-distilbert"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["isotonic-distilbert"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["isotonic-distilbert"]["peak_rss_mb"],
            "comp", 688, sy(88.2), "start",
        ),
        (
            "OpenMed Small 44M",
            "PyTorch 1t · 1.1 GB RAM",
            by_p5["openmed-small-44m-pt"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["openmed-small-44m-pt"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["openmed-small-44m-pt"]["peak_rss_mb"],
            "comp", 872, sy(102.0), "middle",
        ),
        (
            "OpenMed Base 184M",
            "PyTorch 4t · 1.3 GB RAM",
            by_p5["openmed-base-184m-pt"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["openmed-base-184m-pt"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["openmed-base-184m-pt"]["peak_rss_mb"],
            "comp", 996, sy(97.2), "middle",
        ),
        (
            "OpenMed Nemotron-v2",
            "PyTorch 4t · 2.8 GB RAM",
            by_p5["openmed-nemotron-v2 (4 thr)"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["openmed-nemotron-v2 (4 thr)"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["openmed-nemotron-v2 (4 thr)"]["peak_rss_mb"],
            "comp", 1076, sy(84.2), "end",
        ),
        (
            "Piiranha v1",
            "PyTorch 4t · CC BY-NC-ND",
            by_p5["piiranha-v1 (4 thr)"]["panels"]["panel_a"]["cpu_p50_ms"],
            by_p5["piiranha-v1 (4 thr)"]["macro"]["pii_span_cov_rel"] * 100,
            by_p5["piiranha-v1 (4 thr)"]["peak_rss_mb"],
            "comp", 874, sy(59.4), "end",
        ),
    ]

    # Apple M3 Max external systems
    if by_m3:
        m3_specs = [
            ("dataanonymiser-dare-gated", "DARE (NC · gated)†", "1.7 GiB · 48% C / 44% G", "nc", 640, sy(102.0), "middle"),
            ("agnost-pii-pkg", "Agnost PII†", "MIT · 739 MiB · 100% H", "comp", 342, sy(68.2), "end"),
            ("rizzo-pii-0.3b-it", "Rizzo-PII 0.3B†", "MIT · IT-first · 1.5 GiB", "comp", 632, sy(74.8), "end"),
            ("nvidia-gliner-pii", "NVIDIA GLiNER-PII†", "4.8 GiB · 4.0% C safe", "comp", 872, sy(82.4), "end"),
            ("fastino-gliner2-pii-multi", "Fastino GLiNER2†", "4.4 GiB · 37.0% C safe", "comp", 760, sy(69.2), "middle"),
            ("openai-privacy-filter", "OpenAI Privacy Filter†", "Apache-2.0 · 3.7 GiB", "comp", 1076, sy(70.4), "end"),
            ("llmfusion-gliner-multi-pii-v1", "LLMFusion Sidecar†", "GLiNER 5-lbl · 3.6 GiB", "comp", 688, sy(51.4), "end"),
        ]
        for key, lbl, sub, grp, lx, ly, anc in m3_specs:
            if key in by_m3:
                rec = by_m3[key]
                points.append((
                    lbl, sub,
                    rec["panels"]["panel_a"]["cpu_p50_ms"],
                    rec["macro"]["pii_span_cov_rel"] * 100,
                    rec["peak_rss_mib"],
                    grp, lx, ly, anc,
                ))

    parts = _svg_open(
        w,
        h,
        "CPU Speed vs Overall PII Caught (18 Systems)",
        "Log-scale scatter chart comparing CPU latency and average PII span coverage across 5 held-out test sets (1,990 PII documents) for Privacy Engine Option A models and open-source competitors.",
    )
    parts.append(_text(36, 42, "CPU Speed vs. Overall PII Caught (5 Test Sets · 1,990 PII Docs)", size=22, weight="700"))
    parts.append(
        _text(
            36,
            66,
            "Top-left is best: faster per document (log scale) and more PII caught. Bubble size shows peak RAM used.",
            size=13.3,
            fill="#475569",
        )
    )

    # Legend top-right
    parts.append('  <circle cx="716" cy="58" r="6" fill="#0d9488" fill-opacity="0.88" stroke="#0f766e" stroke-width="1.6"/>')
    parts.append(_text(728, 62, "Privacy Engine (Ours)", size=11.6, weight="600", fill="#0f766e"))
    parts.append('  <circle cx="886" cy="58" r="6" fill="#64748b" fill-opacity="0.55" stroke="#475569" stroke-width="1.4"/>')
    parts.append(_text(898, 62, "Commercial / Other", size=11.6, weight="600", fill="#475569"))
    parts.append('  <circle cx="1028" cy="58" r="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.8" stroke-dasharray="3,2"/>')
    parts.append(_text(1040, 62, "NC-only", size=11.6, weight="600", fill="#b45309"))

    parts.append(f'  <rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

    ss_w = sx(32.0) - px0
    ss_h = sy(88.5) - py0
    parts.append(f'  <rect x="{px0 + 1}" y="{py0 + 1}" width="{ss_w:.1f}" height="{ss_h:.1f}" fill="#ccfbf1" fill-opacity="0.46"/>')
    parts.append(f'  <line x1="{sx(32.0):.1f}" y1="{py0}" x2="{sx(32.0):.1f}" y2="{sy(88.5):.1f}" stroke="#0d9488" stroke-opacity="0.35" stroke-dasharray="4,4"/>')
    parts.append(f'  <line x1="{px0}" y1="{sy(88.5):.1f}" x2="{sx(32.0):.1f}" y2="{sy(88.5):.1f}" stroke="#0d9488" stroke-opacity="0.35" stroke-dasharray="4,4"/>')

    for yv in (50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100):
        yy = sy(yv)
        parts.append(f'  <line x1="{px0}" y1="{yy:.1f}" x2="{px0 + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(_text(px0 - 10, yy + 4, f"{yv}%", size=11.2, fill="#64748b", anchor="end"))

    for xv in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000):
        xx = sx(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0 + ph}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = f"{xv / 1000:.0f}s" if xv >= 1000 else f"{xv} ms"
        parts.append(_text(xx, py0 + ph + 19, lbl, size=11.2, fill="#64748b", anchor="middle"))

    parts.append('  <rect x="94" y="138" width="176" height="20" rx="10" fill="#99f6e4"/>')
    parts.append(_text(182, 151.5, "SWEET SPOT: FAST & ACCURATE", size=9.6, weight="700", fill="#0f766e", anchor="middle"))

    parts.append(_text(px0 + pw / 2, py0 + ph + 44, "Typical Speed per Document on CPU (log scale — Faster ←)", size=12.4, weight="600", fill="#334155", anchor="middle"))
    yc = py0 + ph / 2
    parts.append(
        f'  <text x="24" y="{yc:.1f}" font-family="{_esc(FONT)}" font-size="12.4" font-weight="600" '
        f'fill="#334155" text-anchor="middle" transform="rotate(-90 24 {yc:.1f})">Average PII Caught Across 5 Test Sets (Better ↑)</text>'
    )

    order_rank = {"comp": 0, "nc": 1, "ours": 2}
    ordered = sorted(points, key=lambda p: order_rank[p[5]])
    for name, sub, ms, pct, rss, grp, lx, ly, anchor in ordered:
        cx, cy, r = sx(ms), sy(pct), sr(rss)
        if grp == "ours":
            parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#0d9488" fill-opacity="0.88" stroke="#0f766e" stroke-width="1.8"/>')
        elif grp == "nc":
            parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#fef3c7" fill-opacity="0.72" stroke="#d97706" stroke-width="2.0" stroke-dasharray="4,2"/>')
        else:
            parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="#64748b" fill-opacity="0.40" stroke="#475569" stroke-width="1.3"/>')

    for name, sub, ms, pct, rss, grp, lx, ly, anchor in ordered:
        cx, cy, r = sx(ms), sy(pct), sr(rss)
        tx = lx + (4 if anchor == "start" else (-4 if anchor == "end" else 0))
        ty = ly + (15 if ly < cy else -10)
        dist = math.hypot(tx - cx, ty - cy)
        if dist > r + 4:
            ex = cx + (tx - cx) / dist * (r + 1.5)
            ey = cy + (ty - cy) / dist * (r + 1.5)
            lcol = "#0d9488" if grp == "ours" else ("#d97706" if grp == "nc" else "#94a3b8")
            parts.append(f'  <line x1="{ex:.1f}" y1="{ey:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{lcol}" stroke-width="1.05" stroke-opacity="0.72"/>')
        t_col = "#0f766e" if grp == "ours" else ("#b45309" if grp == "nc" else "#1e293b")
        parts.append(_text(lx, ly, name, size=10.3, weight="700" if grp in ("ours", "nc") else "600", fill=t_col, anchor=anchor))
        parts.append(_text(lx, ly + 11.8, f"{pct:.1f}% · {ms:.1f} ms · {sub}", size=8.9, fill="#64748b", anchor=anchor))

    parts.append(
        _text(
            36,
            609,
            "† Measured on Apple M3 Max CPU (macOS 26.6.2, Python 3.12.3); all other rows on Linux Xeon 8581C CPU. Accuracy (Y-axis) is hardware-independent.",
            size=10.3,
            fill="#64748b",
        )
    )
    parts.append(
        _text(
            36,
            627,
            "DARE is gated CC BY-NC 4.0 (non-commercial only; 47.5% C / 44.2% G clean). *Gravitee's training mix includes Panel B's upstream corpus (excluded from ours).",
            size=10.3,
            fill="#64748b",
        )
    )
    parts.append(
        _text(
            36,
            645,
            "Our 4 models shown on standalone Rust CLI (Python ONNX INT8: 90.8%–96.7% at 4.7–27.5 ms). OpenMed Small/Base/Large ONNX INT8 omitted for clarity; see benchmarks/RESULTS.md.",
            size=10.3,
            fill="#64748b",
        )
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_clean_svg(
    p5: list[dict],
    p55: list[dict],
    p55h: list[dict],
    p6h: list[dict] | None = None,
    m3max: dict | None = None,
) -> str:
    by_p5 = {r["name"]: r for r in p5}
    by_p55 = {r["name"]: r for r in p55}
    by_h = {r["name"]: r for r in p55h}
    for r in p6h or []:
        by_h[r["name"]] = r
    by_m3 = {r["name"]: r for r in (m3max or {}).get("systems", [])}

    rows = [
        ("Privacy Engine mini (14M · Ours)", by_p55["base-electra-v3-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_p55["base-electra-v3-i8"]["panels"]["panel_h"]["cpu_p50_ms"], "ours", "96.2% PII"),
        ("OpenMed SuperClinical Base 184M (PT 4t)", by_h["openmed-base-184m-pt"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["openmed-base-184m-pt"]["panels"]["panel_h"]["cpu_p50_ms"], "comp", "93.4% PII"),
        ("Privacy Engine pro (32M · Ours)", by_p55["base-ettin-32m-v2-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_p55["base-ettin-32m-v2-i8"]["panels"]["panel_h"]["cpu_p50_ms"], "ours", "96.7% PII · 0.06% FP"),
        ("Privacy Engine base (17M · Default)", by_p55["base-ettin-17m-v3-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_p55["base-ettin-17m-v3-i8"]["panels"]["panel_h"]["cpu_p50_ms"], "ours", "96.0% PII"),
        ("Gravitee BERT-Small PII (ONNX INT8)", by_h["gravitee-bert-small-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["gravitee-bert-small-i8"]["panels"]["panel_h"]["cpu_p50_ms"], "comp", "84.5% PII"),
        ("OpenMed SuperClinical Small 44M (PT 1t)", by_h["openmed-small-44m-pt"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["openmed-small-44m-pt"]["panels"]["panel_h"]["cpu_p50_ms"], "comp", "94.5% PII"),
        ("Privacy Engine nano (3.5M · Ours)", by_p55["nano-v4-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_p55["nano-v4-i8"]["panels"]["panel_h"]["cpu_p50_ms"], "ours", "90.8% PII"),
        ("Microsoft Presidio (spaCy lg)", by_h["presidio-lg"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["presidio-lg"]["panels"]["panel_h"]["cpu_p50_ms"], "comp", "76.0% PII"),
    ]
    if "piiranha-v1 (4 thr)" in by_h:
        rows.append(("Piiranha v1 (PT 4t · 17-type)", by_h["piiranha-v1 (4 thr)"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["piiranha-v1 (4 thr)"]["panels"]["panel_h"]["cpu_p50_ms"], "comp", "58.7% PII"))
    if "rules-llm" in by_h:
        rows.append(("Privacy Engine Rules (Ours · zero-dep)", by_h["rules-llm"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["rules-llm"]["panels"]["panel_h"]["cpu_p50_ms"], "ours", "63.7% PII"))
    if "openmed-nemotron-v2 (4 thr)" in by_h:
        rows.append(("OpenMed Nemotron-v2 (PT 4t)", by_h["openmed-nemotron-v2 (4 thr)"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["openmed-nemotron-v2 (4 thr)"]["panels"]["panel_h"]["cpu_p50_ms"], "comp", "90.5% PII"))
    if "isotonic-distilbert" in by_h:
        rows.append(("Isotonic DistilBERT v2 (CC BY-NC)", by_h["isotonic-distilbert"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100, by_h["isotonic-distilbert"]["panels"]["panel_h"]["cpu_p50_ms"], "nc", "85.4% PII"))

    m3_clean_defs = [
        ("agnost-pii-pkg", "Agnost PII† (MIT · 32M)", "comp", "75.4% PII"),
        ("openai-privacy-filter", "OpenAI Privacy Filter† (Apache-2.0)", "comp", "76.1% PII"),
        ("rizzo-pii-0.3b-it", "Rizzo-PII 0.3B† (MIT · IT-first)", "comp", "79.3% PII"),
        ("dataanonymiser-dare-gated", "DARE† (CC BY-NC 4.0 · gated)", "nc", "98.3% PII"),
        ("nvidia-gliner-pii", "NVIDIA GLiNER-PII† (4.8 GiB)", "comp", "88.4% PII"),
        ("fastino-gliner2-pii-multi", "Fastino GLiNER2† (4.4 GiB)", "comp", "75.1% PII"),
        ("llmfusion-gliner-multi-pii-v1", "LLMFusion Sidecar† (GLiNER 5-lbl)", "comp", "54.2% PII"),
    ]
    for key, lbl, grp, pii_tag in m3_clean_defs:
        if key in by_m3:
            rec = by_m3[key]
            rows.append((lbl, rec["panels"]["panel_h"]["clean_unchanged_rate"] * 100, rec["panels"]["panel_h"]["cpu_p50_ms"], grp, pii_tag))

    rows.sort(key=lambda r: (r[1], -r[2]), reverse=True)

    g17_old = by_p5["base-ettin-17m-v2-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    g17_new = by_p55["base-ettin-17m-v3-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    gel_old = by_p5["base-electra-v2-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    gel_new = by_p55["base-electra-v3-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    g32_old = by_p5["base-ettin-32m-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    g32_new = by_p55["base-ettin-32m-v2-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    gn_old = by_p5["nano-v3-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100
    gn_new = by_p55["nano-v4-i8"]["panels"]["panel_g"]["clean_unchanged_rate"] * 100

    bx0, bw_max = 376, 420
    y0, row_h = 102, 33
    banner_y = y0 + len(rows) * row_h + 24
    w, h = 1120, banner_y + 104
    parts = _svg_open(
        w,
        h,
        "Leaving Normal Safe Documents Untouched (19 Systems)",
        "Horizontal bar chart comparing whole-document clean preservation on 300 unseen real technical documents (Panel H: IETF RFCs, Flask, scikit-learn, and Python stdlib docs) across 19 systems.",
    )
    parts.append(_text(36, 42, "Leaving Safe Documents Untouched (Panel H · 300 Unseen Tech Docs · 19 Systems)", size=21.2, weight="700"))
    parts.append(
        _text(
            36,
            66,
            "Out of 100 zero-PII technical documents, how many pass through 100% unchanged? Always read alongside PII Caught (pill badge).",
            size=12.8,
            fill="#475569",
        )
    )

    for pct in (0, 25, 50, 75, 100):
        gx = bx0 + bw_max * (pct / 100.0)
        parts.append(f'  <line x1="{gx:.1f}" y1="{y0 - 8}" x2="{gx:.1f}" y2="{y0 + len(rows) * row_h - 6}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(_text(gx, y0 + len(rows) * row_h + 11, f"{pct}%", size=10.8, fill="#64748b", anchor="middle"))

    for i, (label, pct, ms, grp, tag) in enumerate(rows):
        yy = y0 + i * row_h
        bar_w = max(4.0, bw_max * (pct / 100.0))
        bar_fill = "#0d9488" if grp == "ours" else ("#d97706" if grp == "nc" else "#94a3b8")
        txt_fill = "#0f766e" if grp == "ours" else ("#b45309" if grp == "nc" else "#334155")
        parts.append(_text(bx0 - 12, yy + 16, label, size=11.6, weight="700" if grp == "ours" else "500", fill=txt_fill, anchor="end"))
        parts.append(f'  <rect x="{bx0}" y="{yy + 3}" width="{bw_max}" height="20" rx="5" fill="#f1f5f9"/>')
        parts.append(f'  <rect x="{bx0}" y="{yy + 3}" width="{bar_w:.1f}" height="20" rx="5" fill="{bar_fill}"/>')
        parts.append(_text(bx0 + bw_max + 12, yy + 17.5, f"{pct:.1f}%", size=12.0, weight="700", fill=txt_fill))
        pill_x = bx0 + bw_max + 68
        pill_fill = "#f0fdfa" if grp == "ours" else ("#fffbeb" if grp == "nc" else "#f1f5f9")
        pill_stroke = "#99f6e4" if grp == "ours" else ("#fcd34d" if grp == "nc" else "#cbd5e1")
        pill_fg = "#0f766e" if grp == "ours" else ("#92400e" if grp == "nc" else "#475569")
        pill_txt = f"{ms:.1f} ms · {tag}"
        pw_est = min(226, max(124, len(pill_txt) * 6.0 + 18))
        parts.append(f'  <rect x="{pill_x}" y="{yy + 4}" width="{pw_est:.0f}" height="18" rx="9" fill="{pill_fill}" stroke="{pill_stroke}" stroke-width="1"/>')
        parts.append(_text(pill_x + pw_est / 2, yy + 16.5, pill_txt, size=9.8, weight="600", fill=pill_fg, anchor="middle"))

    parts.append(f'  <rect x="36" y="{banner_y}" width="1048" height="62" rx="12" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>')
    parts.append(_text(54, banner_y + 22, "Real everyday prose also jumped sharply for our models (Panel G · before → after real clean training):", size=11.8, weight="700", fill="#0f766e"))
    parts.append(
        _text(
            54,
            banner_y + 42,
            f"base (17M): {g17_old:.1f}% → {g17_new:.1f}% (+{g17_new - g17_old:.1f} pts)   ·   "
            f"mini (14M): {gel_old:.1f}% → {gel_new:.1f}% (+{gel_new - gel_old:.1f} pts)   ·   "
            f"pro (32M): {g32_old:.1f}% → {g32_new:.1f}% (+{g32_new - g32_old:.1f} pts)   ·   "
            f"nano (3.5M): {gn_old:.1f}% → {gn_new:.1f}% (+{gn_new - gn_old:.1f} pts)",
            size=11.0,
            weight="500",
            fill="#115e59",
        )
    )
    parts.append(
        _text(
            560,
            banner_y + 84,
            "† Measured on Apple M3 Max CPU (macOS 26.6.2); all other rows on Linux Xeon 8581C CPU. Orange bars indicate non-commercial (CC BY-NC 4.0) licenses.",
            size=10.3,
            fill="#64748b",
            anchor="middle",
        )
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_model_picker_svg(p55: list[dict], p55_rust: list[dict]) -> str:
    by_p = {r["name"]: r for r in p55}
    by_r = {r["name"]: r for r in p55_rust}

    cards = [
        {
            "badge": "RECOMMENDED DEFAULT",
            "name": "base",
            "scale": "16.9M params · ModernBERT · MIT",
            "sub": "Best balance · ~90% of apps",
            "disk": "59.6 MB",
            "ram": f"{by_r['rust-base-ettin-17m-v3-i8']['peak_rss_mb']:.0f} MB",
            "speed": f"{by_r['rust-base-ettin-17m-v3-i8']['panels']['panel_a']['cpu_p50_ms']:.1f} ms",
            "tps": f"{by_r['rust-base-ettin-17m-v3-i8']['panel_a_4core_docs_per_sec']:.0f} docs/s (4c)",
            "pii": by_r["rust-base-ettin-17m-v3-i8"]["macro"]["pii_span_cov_rel"] * 100,
            "crit": by_r["rust-base-ettin-17m-v3-i8"]["macro"]["pii_crit_cov_all"] * 100,
            "clean_h": by_p["base-ettin-17m-v3-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100,
            "clean_note": "100% tricky safe (C) · 81% G",
            "repo": "base",
            "primary": True,
        },
        {
            "badge": "TINY FOOTPRINT",
            "name": "mini",
            "scale": "13.5M params · ELECTRA · Apache-2.0",
            "sub": "Edge devices, laptops & small containers",
            "disk": "14.3 MB",
            "ram": f"{by_r['rust-base-electra-v3-i8']['peak_rss_mb']:.0f} MB",
            "speed": f"{by_r['rust-base-electra-v3-i8']['panels']['panel_a']['cpu_p50_ms']:.1f} ms",
            "tps": f"{by_r['rust-base-electra-v3-i8']['panel_a_4core_docs_per_sec']:.0f} docs/s (4c)",
            "pii": by_r["rust-base-electra-v3-i8"]["macro"]["pii_span_cov_rel"] * 100,
            "crit": by_r["rust-base-electra-v3-i8"]["macro"]["pii_crit_cov_all"] * 100,
            "clean_h": by_p["base-electra-v3-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100,
            "clean_note": "100% tricky safe (C) · 82% G",
            "repo": "mini",
            "primary": False,
        },
        {
            "badge": "MAX RECALL & SAFETY",
            "name": "pro",
            "scale": "32.1M params · ModernBERT · MIT",
            "sub": "Highest accuracy & org recall",
            "disk": "102.2 MB",
            "ram": f"{by_r['rust-base-ettin-32m-v2-i8']['peak_rss_mb']:.0f} MB",
            "speed": f"{by_r['rust-base-ettin-32m-v2-i8']['panels']['panel_a']['cpu_p50_ms']:.1f} ms",
            "tps": f"{by_r['rust-base-ettin-32m-v2-i8']['panel_a_4core_docs_per_sec']:.0f} docs/s (4c)",
            "pii": by_r["rust-base-ettin-32m-v2-i8"]["macro"]["pii_span_cov_rel"] * 100,
            "crit": by_r["rust-base-ettin-32m-v2-i8"]["macro"]["pii_crit_cov_all"] * 100,
            "clean_h": by_p["base-ettin-32m-v2-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100,
            "clean_note": "0.06% FP chars (H) · 99.5% C",
            "repo": "pro",
            "primary": False,
        },
        {
            "badge": "FIREHOSE SPEED",
            "name": "nano",
            "scale": "3.5M params · Dilated CNN · Apache-2.0",
            "sub": "High-volume logs & telemetry streams",
            "disk": "4.2 MB",
            "ram": f"{by_r['rust-nano-v4-i8']['peak_rss_mb']:.0f} MB",
            "speed": f"{by_r['rust-nano-v4-i8']['panels']['panel_a']['cpu_p50_ms']:.1f} ms",
            "tps": f"{by_r['rust-nano-v4-i8']['panel_a_4core_docs_per_sec']:,.0f} docs/s (4c)",
            "pii": by_r["rust-nano-v4-i8"]["macro"]["pii_span_cov_rel"] * 100,
            "crit": by_r["rust-nano-v4-i8"]["macro"]["pii_crit_cov_all"] * 100,
            "clean_h": by_p["nano-v4-i8"]["panels"]["panel_h"]["clean_unchanged_rate"] * 100,
            "clean_note": "Custom CNN · Stage 2 cascade",
            "repo": "nano",
            "primary": False,
        },
    ]

    w, h = 1120, 474
    parts = _svg_open(
        w,
        h,
        "Which Privacy Engine Model Should You Pick?",
        "Comparison card grid for the four standardized Privacy Engine ONNX INT8 CPU models: base (16.9M, default), mini (13.5M, tiny footprint), pro (32.1M, max recall), and nano (3.5M, firehose speed).",
    )
    parts.append(_text(36, 42, "Which Privacy Engine Model Should You Pick?", size=23, weight="700"))
    parts.append(
        _text(
            36,
            66,
            'Call PrivacyEngine(model="base") — or "nano", "mini", "pro". All 4 run locally via ONNX INT8 with zero PyTorch required.',
            size=13.5,
            fill="#475569",
        )
    )

    cw, ch, gap, y0 = 250, 344, 20, 92
    for idx, c in enumerate(cards):
        cx = 30 + idx * (cw + gap)
        prim = c["primary"]
        border = "#0d9488" if prim else "#cbd5e1"
        bg = "#f0fdfa" if prim else "#f8fafc"
        parts.append(
            f'  <rect x="{cx}" y="{y0}" width="{cw}" height="{ch}" rx="14" fill="{bg}" stroke="{border}" '
            f'stroke-width="{"2.2" if prim else "1.3"}" filter="url(#card-shadow)"/>'
        )
        parts.append(f'  <rect x="{cx + 12}" y="{y0}" width="{cw - 24}" height="5" rx="2.5" fill="{"#0d9488" if prim else "#64748b"}"/>')

        badge_bg = "#0f766e" if prim else "#e2e8f0"
        badge_fg = "#ffffff" if prim else "#334155"
        parts.append(f'  <rect x="{cx + 16}" y="{y0 + 18}" width="{cw - 32}" height="22" rx="11" fill="{badge_bg}"/>')
        parts.append(_text(cx + cw / 2, y0 + 32.5, c["badge"], size=10, weight="700", fill=badge_fg, anchor="middle"))

        parts.append(_text(cx + 16, y0 + 66, c["name"], size=22, weight="700", fill="#0f172a"))
        parts.append(_text(cx + 16, y0 + 84, c["scale"], size=10.1, weight="600", fill="#0f766e" if prim else "#334155"))
        parts.append(_text(cx + 16, y0 + 100, c["sub"], size=10.8, fill="#475569"))

        sy_grid = y0 + 114
        specs = [
            ("DOWNLOAD", c["disk"], 0, 0),
            ("RAM (RUST)", c["ram"], 1, 0),
            ("SPEED (1C)", c["speed"], 0, 1),
            ("THROUGHPUT", c["tps"].replace(" (4c)", ""), 1, 1),
        ]
        for lbl, val, col_i, row_i in specs:
            sx_b = cx + 16 + col_i * 114
            sy_b = sy_grid + row_i * 42
            parts.append(f'  <rect x="{sx_b}" y="{sy_b}" width="104" height="36" rx="7" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(_text(sx_b + 8, sy_b + 13, lbl, size=8.5, weight="700", fill="#64748b"))
            parts.append(_text(sx_b + 8, sy_b + 28, val, size=11.6, weight="700", fill="#0f172a"))

        bars = [
            ("PII Caught (mSpan)", c["pii"], "#0d9488" if prim else "#0284c7"),
            ("High-Risk Secrets", c["crit"], "#059669"),
            ("Safe Tech Docs (H)", c["clean_h"], "#0f766e" if prim else "#64748b"),
        ]
        bar_y0 = y0 + 212
        bar_w_full = cw - 32
        for bi, (blbl, bval, bcol) in enumerate(bars):
            by = bar_y0 + bi * 32
            parts.append(_text(cx + 16, by + 10, blbl, size=10.5, weight="600", fill="#334155"))
            parts.append(_text(cx + cw - 16, by + 10, f"{bval:.1f}%", size=10.8, weight="700", fill="#0f172a", anchor="end"))
            parts.append(f'  <rect x="{cx + 16}" y="{by + 15}" width="{bar_w_full}" height="8" rx="4" fill="#e2e8f0"/>')
            fw = max(4.0, bar_w_full * (bval / 100.0))
            parts.append(f'  <rect x="{cx + 16}" y="{by + 15}" width="{fw:.1f}" height="8" rx="4" fill="{bcol}"/>')

        parts.append(_text(cx + 16, y0 + 317, c["clean_note"], size=10.2, fill="#64748b"))
        parts.append(_text(cx + 16, y0 + 333, f"TheBoringDept/privacy-engine-{c['repo']}", size=9.2, fill="#475569", family=MONO))

    parts.append(
        _text(
            560,
            456,
            "Speed, RAM, and PII Caught measured on standalone Rust CLI (4-core throughput on Panel A). Python ONNX INT8 achieves nearly identical accuracy with ~10–30% higher latency.",
            size=10.6,
            fill="#64748b",
            anchor="middle",
        )
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_components_svg() -> str:
    w, h = 1120, 690
    parts = _svg_open(
        w,
        h,
        "How Privacy Engine Components Fit Together",
        "Four-tier component map showing app entry points (Python SDK, LLMGuard, ASGI middleware, Rust CLI and sidecar), the local CPU protection pipeline, optional vault/Rust/budget layers, and SHA-256 verified local assets.",
    )
    parts.append(_text(36, 42, "How Privacy Engine Components Fit Together", size=23, weight="700"))
    parts.append(
        _text(
            36,
            66,
            "Everything runs locally inside your app or sidecar — swap detectors, turn on Rust speed, or add cross-call budgets as you grow.",
            size=13.5,
            fill="#475569",
        )
    )

    def box(
        x: float,
        y: float,
        bw: float,
        bh: float,
        title: str,
        lines: list[str],
        *,
        fill: str = "#ffffff",
        stroke: str = "#cbd5e1",
        accent: str | None = "#0d9488",
        title_fill: str = "#0f172a",
        sub_fill: str = "#475569",
        title_size: float = 12.6,
        line_size: float = 10.9,
        line_h: float = 15.5,
        mono_sub: bool = False,
    ) -> None:
        parts.append(
            f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="11" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="1.3" filter="url(#card-shadow)"/>'
        )
        if accent:
            parts.append(f'  <rect x="{x + 10}" y="{y}" width="{bw - 20}" height="3.5" rx="1.8" fill="{accent}"/>')
        parts.append(_text(x + 14, y + 23, title, size=title_size, weight="700", fill=title_fill))
        fam = MONO if mono_sub else FONT
        for i, ln in enumerate(lines):
            parts.append(_text(x + 14, y + 42 + i * line_h, ln, size=line_size, fill=sub_fill, family=fam))

    # Tier 1: App entry points
    parts.append('  <rect x="28" y="88" width="1064" height="118" rx="15" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <rect x="46" y="102" width="270" height="22" rx="11" fill="#0f766e"/>')
    parts.append(_text(181, 117, "TIER 1  ·  HOW YOUR APP CALLS IT", size=10.2, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(_text(1070, 117, "Pick Python SDK, middleware, CLI, or HTTP sidecar", size=11.0, fill="#64748b", anchor="end"))

    t1 = [
        (48, "PrivacyEngine", ["protect(), protect_batch(),", "JSON, dicts & tables"]),
        (308, "LLMGuard / AsyncLLMGuard", ["Chat messages, tool calls &", "streaming-safe restore"]),
        (568, "PrivacyASGIMiddleware", ["Zero-dep FastAPI / Starlette", "JSON request protection"]),
        (828, "Rust CLI & HTTP Sidecar", ["privacy-engine-rs & server", "(axum 0.8 + SQLite WAL)"]),
    ]
    for bx, bt, bl in t1:
        box(bx, 132, 244, 62, bt, bl, accent="#0d9488", line_size=10.6, line_h=14.2)

    # Arrows Tier 1 -> Tier 2
    for ax in (170, 430, 690, 950):
        parts.append(f'  <line x1="{ax}" y1="206" x2="{ax}" y2="226" stroke="#0d9488" stroke-width="2" marker-end="url(#arrow-teal)"/>')

    # Tier 2: Protection pipeline
    parts.append('  <rect x="28" y="228" width="1064" height="146" rx="15" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.3"/>')
    parts.append('  <rect x="46" y="242" width="320" height="22" rx="11" fill="#0f766e"/>')
    parts.append(_text(206, 257, "TIER 2  ·  LOCAL CPU PROTECTION PIPELINE", size=10.2, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(_text(1070, 257, "100% offline during scanning · Zero PyTorch for ONNX INT8", size=11.0, fill="#115e59", anchor="end"))

    t2 = [
        (48, "1. Normalizer", ["normalize.py", "Flattens look-alike letters &", "hidden chars; keeps offsets."]),
        (310, "2. Hybrid Detector", ["recognise.py · detectors/", "Checksums + us/uk/eu/sg packs", "+ ONNX INT8 or HF/GLiNER."]),
        (572, "3. Policy & Conflicts", ["policy.py", "Applies llm / redact / strict", "preset & overlap rules."]),
        (834, "4. Residual Safety Gate", ["engine.py", "Re-scans final output; blocks", "if residual PII is caught."]),
    ]
    for bx, bt, bl in t2:
        box(bx, 274, 238, 86, bt, bl, stroke="#99f6e4", accent="#0d9488", line_size=10.5, line_h=15.0)
    for ax1, ax2 in ((286, 308), (548, 570), (810, 832)):
        parts.append(f'  <line x1="{ax1}" y1="317" x2="{ax2}" y2="317" stroke="#0d9488" stroke-width="2" marker-end="url(#arrow-teal)"/>')

    # Arrows Tier 2 -> Tier 3
    for ax in (210, 560, 910):
        parts.append(f'  <line x1="{ax}" y1="374" x2="{ax}" y2="394" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-slate)"/>')

    # Tier 3: Optional safety, speed & budget layers
    parts.append('  <rect x="28" y="396" width="1064" height="128" rx="15" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <rect x="46" y="410" width="372" height="22" rx="11" fill="#334155"/>')
    parts.append(_text(232, 425, "TIER 3  ·  OPTIONAL SAFETY, SPEED & BUDGET LAYERS", size=10.2, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(_text(1070, 425, "Enable only what your workload needs", size=11.0, fill="#64748b", anchor="end"))

    box(
        48, 440, 324, 72,
        "RAM Session Vault & Restore",
        ["Random [[pe:...]] tokens scoped per chat.", "Cleared on close, TTL, or DELETE."],
        fill="#ecfdf5", stroke="#6ee7b7", accent="#059669", title_fill="#065f46", sub_fill="#047857", line_size=10.8,
    )
    box(
        398, 440, 324, 72,
        "Optional Rust Core & PyO3",
        ["SIMD DFA rules, zero-copy ONNX & 3-stage", "Cascade (up to 1,078 docs/s on 4 cores)."],
        fill="#eff6ff", stroke="#93c5fd", accent="#0284c7", title_fill="#0c4a6e", sub_fill="#1e40af", line_size=10.8,
    )
    box(
        748, 440, 324, 72,
        "Layer 2 Budget Ledger (Optional)",
        ["ActionBudgetGate + SQLite WAL tracks", "cumulative leaks per shared audience."],
        fill="#fffbeb", stroke="#fcd34d", accent="#b45309", title_fill="#78350f", sub_fill="#92400e", line_size=10.8,
    )

    # Arrows Tier 3 -> Tier 4
    for ax in (319, 841):
        parts.append(f'  <line x1="{ax}" y1="524" x2="{ax}" y2="544" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-slate)"/>')

    # Tier 4: Verified local assets
    parts.append('  <rect x="28" y="546" width="1064" height="100" rx="15" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.2"/>')
    parts.append('  <rect x="46" y="560" width="398" height="22" rx="11" fill="#475569"/>')
    parts.append(_text(245, 575, "TIER 4  ·  VERIFIED LOCAL ASSETS & PLUGGABLE ADAPTERS", size=10.2, weight="700", fill="#ffffff", anchor="middle"))
    parts.append(_text(1070, 575, "Zero downloads on scan · SHA-256 verified before load", size=11.0, fill="#475569", anchor="end"))

    parts.append('  <rect x="48" y="589" width="542" height="44" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append(_text(62, 608, "hub.py SHA-256 Pinned ONNX INT8 Models (Local Cache)", size=11.8, weight="700", fill="#0f172a"))
    parts.append(_text(62, 624, "4.2–102.2 MB · TheBoringDept: base (17M), mini (14M), pro (32M), nano (3.5M)", size=9.4, fill="#0f766e", family=MONO))

    parts.append('  <rect x="610" y="589" width="462" height="44" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append(_text(624, 608, "Local Policy Files & Optional External Adapters", size=11.8, weight="700", fill="#0f172a"))
    parts.append(_text(624, 624, "Zero-dep JSON default · Optional YAML, HF, GLiNER & Presidio extras", size=10.3, fill="#475569"))

    parts.append(
        _text(
            560,
            669,
            "Fail-closed boundary: missing, symlinked, or SHA-256-mismatched models raise ModelUnavailable — never silently downgrading to rules or raw text.",
            size=11.4,
            weight="500",
            fill="#475569",
            anchor="middle",
        )
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def build_deployment_placement_svg() -> str:
    w, h = 1120, 520
    parts = _svg_open(
        w,
        h,
        "Where to Place Privacy Engine in Your Stack",
        "Deployment diagram showing PrivacyASGIMiddleware running first before request loggers, Sentry, APM, and LLM routes, alongside what passes through unchanged and how session state lifetime works.",
    )
    parts.append(_text(36, 42, "Where to Place Privacy Engine in Your Stack", size=23, weight="700"))
    parts.append(
        _text(
            36,
            66,
            "Put PrivacyASGIMiddleware FIRST in the request path so loggers, error trackers, and LLMs receive masked JSON bodies.",
            size=13.5,
            fill="#475569",
        )
    )

    # Main request pipeline box
    parts.append('  <rect x="28" y="88" width="1064" height="196" rx="15" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <rect x="46" y="102" width="538" height="22" rx="11" fill="#0f766e"/>')
    parts.append(_text(315, 117, "REQUEST FLOW  ·  FASTAPI / STARLETTE (ADD LAST IN CODE SO IT RUNS FIRST)", size=10.2, weight="700", fill="#ffffff", anchor="middle"))

    def pnode(x: float, cw: float, title: str, lines: list[str], *, fill="#ffffff", stroke="#cbd5e1", accent="#0d9488", stroke_w="1.4", dash=False, title_fill="#0f172a", mono_idx: set[int] | None = None):
        da = ' stroke-dasharray="6,4"' if dash else ""
        parts.append(
            f'  <rect x="{x}" y="140" width="{cw}" height="106" rx="12" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_w}"{da} filter="url(#card-shadow)"/>'
        )
        if accent:
            parts.append(f'  <rect x="{x + 10}" y="140" width="{cw - 20}" height="4" rx="2" fill="{accent}"/>')
        parts.append(_text(x + 13, 166, title, size=12.4, weight="700", fill=title_fill))
        for i, ln in enumerate(lines):
            fam = MONO if (mono_idx and i in mono_idx) else FONT
            col = "#0f766e" if fam == MONO else "#475569"
            sz = 9.9 if fam == MONO else 10.9
            parts.append(_text(x + 13, 187 + i * 16.5, ln, size=sz, fill=col, family=fam))

    pnode(
        48, 168, "User Request",
        ["Raw JSON body", "POST / PUT / PATCH", "Contains real PII"],
        fill="#fef2f2", stroke="#fca5a5", accent="#dc2626", title_fill="#991b1b",
    )
    pnode(
        244, 210, "PrivacyASGIMiddleware",
        ["Runs FIRST before logs", "Masks JSON on listed paths", "(added LAST in FastAPI)"],
        fill="#f0fdfa", stroke="#0d9488", accent="#0d9488", stroke_w="2.0", title_fill="#0f766e",
    )
    pnode(
        482, 192, "Logs · Sentry · APM",
        ["Request logger & traces", "See masked JSON only", "Disable raw body capture"],
        fill="#ffffff", stroke="#cbd5e1", accent="#059669",
    )
    pnode(
        702, 174, "App Route / LLM",
        ["Tokens for detected PII", "[[pe:person:a1b2]]", "96–97% caught in evals"],
        fill="#f1f5f9", stroke="#64748b", accent=None, dash=True, title_fill="#334155", mono_idx={1},
    )
    pnode(
        904, 168, "Local Restore",
        ["Swaps tokens back", "for the user reply", "Vault closed on end"],
        fill="#ecfdf5", stroke="#34d399", accent="#059669", title_fill="#065f46",
    )

    for ax1, ax2, col, mkr in (
        (216, 242, "#64748b", "arrow-slate"),
        (454, 480, "#0d9488", "arrow-teal"),
        (674, 700, "#0d9488", "arrow-teal"),
        (876, 902, "#64748b", "arrow-slate"),
    ):
        parts.append(f'  <line x1="{ax1}" y1="193" x2="{ax2}" y2="193" stroke="{col}" stroke-width="2" marker-end="url(#{mkr})"/>')

    # Note beneath middleware node
    parts.append('  <rect x="244" y="254" width="430" height="21" rx="10" fill="#e2e8f0"/>')
    parts.append(_text(459, 268.2, 'RAM-only session lives in scope["state"]["privacy"] — cleared when request ends', size=10.0, weight="600", fill="#334155", anchor="middle"))

    # Bottom warning & lifetime cards
    parts.append('  <rect x="28" y="302" width="538" height="170" rx="14" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.3"/>')
    parts.append('  <rect x="40" y="302" width="514" height="4" rx="2" fill="#d97706"/>')
    parts.append(_text(48, 330, "What Passes Through Unchanged", size=14.2, weight="700", fill="#78350f"))
    parts.append(_text(48, 350, "Protect these explicitly with engine.protect() or keep user text out of them:", size=11.0, fill="#92400e"))
    left_bullets = [
        "•  Routes omitted from paths=[...] (leave paths empty to cover all routes)",
        "•  Non-JSON bodies: forms, multipart uploads, and plain text",
        "•  URL query strings, HTTP headers, and cookies",
        "•  WebSocket messages",
        "•  External SDK body capture (Sentry: max_request_body_size=\"never\")",
    ]
    for i, ln in enumerate(left_bullets):
        parts.append(_text(48, 374 + i * 19.0, ln, size=10.9, fill="#78350f"))

    parts.append('  <rect x="586" y="302" width="506" height="170" rx="14" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.3"/>')
    parts.append('  <rect x="598" y="302" width="482" height="4" rx="2" fill="#dc2626"/>')
    parts.append(_text(606, 330, "Treat Session State & Vault Lifetime Carefully", size=14.2, weight="700", fill="#991b1b"))
    parts.append(_text(606, 350, "Session vaults hold the reversible mapping back to real values:", size=11.0, fill="#b91c1c"))
    right_bullets = [
        "•  request.state.privacy holds the live restore session —",
        "    never log, serialize, return, or cache it.",
        "•  Python: RAM-only; cleared on session.close() or request finish.",
        "•  Rust sidecar: idle TTL (--session-ttl-secs, default 900s;",
        "    0 disables) + immediate DELETE /v1/sessions/{session_id}.",
    ]
    for i, ln in enumerate(right_bullets):
        parts.append(_text(606, 374 + i * 19.0, ln, size=10.9, fill="#7f1d1d"))

    parts.append(
        _text(
            560,
            498,
            "Rule of thumb: Privacy Engine only protects what it reads first. Place it at the outermost edge before any logger, tracer, or queue.",
            size=11.4,
            weight="500",
            fill="#475569",
            anchor="middle",
        )
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p5 = json.loads((EVAL_DIR / "phase5_results.json").read_text(encoding="utf-8"))
    p55 = json.loads((EVAL_DIR / "phase55_results.json").read_text(encoding="utf-8"))
    p55h = json.loads((EVAL_DIR / "phase55_panel_h_comp.json").read_text(encoding="utf-8"))
    p55r = json.loads((EVAL_DIR / "phase55_rust_results.json").read_text(encoding="utf-8"))
    p6h_path = EVAL_DIR / "phase6_panel_h_extra.json"
    p6h = json.loads(p6h_path.read_text(encoding="utf-8")) if p6h_path.exists() else None
    m3_path = ROOT / "benchmarks" / "m3max_external_8panel.json"
    m3max = json.loads(m3_path.read_text(encoding="utf-8")) if m3_path.exists() else None

    outputs = {
        "architecture.svg": build_architecture_svg(),
        "components_architecture.svg": build_components_svg(),
        "deployment_placement.svg": build_deployment_placement_svg(),
        "pareto_speed_vs_accuracy.svg": build_pareto_svg(p5, p55r, m3max),
        "clean_text_preservation.svg": build_clean_svg(p5, p55, p55h, p6h, m3max),
        "model_picker.svg": build_model_picker_svg(p55, p55r),
    }
    for name, body in outputs.items():
        dst = OUT_DIR / name
        dst.write_text(body, encoding="utf-8")
        print(f"Wrote {dst} ({len(body)} bytes)")


if __name__ == "__main__":
    main()
