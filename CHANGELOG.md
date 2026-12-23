# Changelog

All notable changes to this project will be documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [0.2.12] - 2026-12-23

### Added
- Phone detection covers international numbers: 8 to 15 digits after a `+`
  (e.g. `+44 20 7123 4567`) or in a `wa.me` link (e.g. `wa.me/442071234567`).

### Fixed
- Phone detection no longer matches digits inside a longer number, such as
  `026-1234567` in `CVE-2026-1234567`, the tail of a long numeric seed, or a
  long numeric ID in a URL.

## [0.2.11] - 2026-12-04

### Added
- `detect()` takes `min_redact_confidence: float = 0.0`. Only detections with
  confidence at or above it are redacted in `redacted_text`; all detections are
  still returned in `detections`.
- `detect()` takes `min_confidence`, a per-type dict (e.g. `{"PERSON": 0.3}`)
  that overrides `min_redact_confidence` for the listed types, so the
  low-confidence "bare" name tier (0.20) can be left unredacted without also
  skipping low-confidence secret matches.
- Thresholds outside 0.0–1.0 raise `ValueError`.

### Unchanged
- Default output is the same as before: with no threshold every detection is
  redacted.

## [0.2.5] - 2026-03-04

### Updated release Release
- Bug fixes
- Licensing update

## [0.2.4] - 2026-03-02

### Updated release Release
- Better heuristic detection of harmful text to include self-harm and doxxing
- Added SpaCy NER detection in AI mode

**Zero Harm AI Detectors** is a privacy and content safety detection library
offering two modes through a single unified API.

#### Unified API

- `detect(text)` defaults to heuristic path.
- `detect(text, ai_config=AIConfig(...))` enables AI path.
- `targets=DetectTarget...` controls what is scanned (`PII`, `SECRET`, `HARMFUL`).

#### PII Detection

| Type | Heuristic | AI |
|------|-------|----|
| Email | ✅ 99% | ✅ 99% |
| Phone | ✅ 95% | ✅ 95% |
| SSN | ✅ 98% | ✅ 98% |
| Credit Card (Luhn) | ✅ 99% | ✅ 99% |
| Bank Account | ✅ 90% | ✅ 90% |
| Date of Birth | ✅ 85% | ✅ 85% |
| Address | ✅ 85% | ✅ 85% |
| Person Name | ⚠️ 30–40% | ✅ 85–95% |
| Location | ❌ | ✅ 80–90% |
| Organisation | ❌ | ✅ 75–85% |

#### Secrets Detection (Three-Tier)

- **Tier 1** — Structured prefixes: OpenAI, AWS, GitHub, Stripe, Slack, Google,
  Twilio, SendGrid, npm, PyPI, Anthropic
- **Tier 2** — AWS Secret Access Key (context + entropy)
- **Tier 3** — Generic secrets (context keyword + entropy threshold)

#### Harmful Content Detection

Six pattern categories with multi-factor severity:

| Category | Severity trigger |
|----------|-----------------|
| `identity_hate` | Always **high** |
| `threat_phrases` | Always **high** |
| `threat` (word) | **medium** / **high** depending on count |
| `toxic` | Contributes to escalation |
| `insult` | Contributes to escalation |
| `obscene` | Contributes to escalation |

AI harmful behavior:
- Attempts transformer harmful classification first.
- Falls back to heuristic harmful classification if transformer backend/model is unavailable or fails.

#### Redaction Strategies

`token` · `mask_all` · `mask_last4` · `hash`

#### Architecture

- `core_patterns.py` — single source of truth for all patterns, validators,
  result types, and redaction utilities
- `heuristic_detectors.py` — heuristic detection mode
- `ai_detectors.py` — AI detection mode (optional dependency)
- `input_validation.py` — DoS/ReDoS protection

#### Dependencies

| Install | Dependencies |
|---------|-------------|
| `pip install zero_harm_ai_detectors` | `heuristic` only |
| `pip install zero_harm_ai_detectors[ai]` | + `transformers`, `torch`, `spacy`, `sentencepiece` |
