# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.3.x` | Yes (best-effort security fixes) |
| `< 0.3` | No |

## Reporting a Vulnerability

**Do not open a public Issue, Pull Request, or Discussion for a security vulnerability.**

Please report vulnerabilities privately through GitHub Private Vulnerability Reporting:

- **Private Security Advisory:** https://github.com/theboringdept-oss/privacy-engine/security/advisories/new

> **Never include real personal data (PII), customer messages, live API keys, or unpatched bypass exploits in public Issues or Discussions.** Always replace real values with invented placeholders (for example, `alice@example.invalid` or `4111-1111-1111-1111`).

## What to Include

- A clear summary of the issue and potential impact
- Affected component and version/commit (for example, `hub.py`, `privacy-engine-server`, `privacy-engine-core`, or `v0.3.0a1`)
- Minimal **synthetic** steps to reproduce the issue
- Any suggested fix or mitigation (optional)

## Scope

**In scope (report privately):**
- Fail-closed bypasses (for example, silent fallback to raw text or unrequested rules when a model fails to load or detect)
- Integrity/supply-chain issues in `src/privacy_engine/hub.py` (SHA-256 verification, HTTPS enforcement, symlink handling, or path traversal)
- Session vault leaks, cross-session bleed, or idle TTL / `DELETE /v1/sessions/{session_id}` bypasses in Python or `privacy-engine-server`
- Layer 2 SQLite disclosure budget (`privacy_engine.disclosure`) bypasses or double-spend races
- ReDoS, memory exhaustion, or panic/crash bugs triggered by untrusted text inputs

**Out of scope for private security advisories:**
- General statistical NER false positives or false negatives on free-form text (no neural PII detector achieves 100% recall). Please use the **Detection Feedback (Missed PII / False Positive)** issue form with **invented/synthetic text only**.
- General usage questions or feature ideas (please use GitHub Discussions).

## Response Timeline

This is a maintainer-run open-source project. On a best-effort basis, we aim to:

- Acknowledge private reports within **72 hours**
- Share an initial assessment and plan once reproduced
- Coordinate a fix and public disclosure credit (if you want credit) before publishing details
