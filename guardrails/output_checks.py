"""
Output guardrail checks.

Scans LLM responses before they reach the user:
  1. PII leakage detection (Presidio)
  2. Refusal bypass detection (LLM pretending a blocked topic is fine)
  3. Keyword / phrase blocklist check
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict

from guardrails.input_checks import (
    GuardrailResult,
    _get_presidio_analyzer,
    redact_pii,
)
from guardrails.policy import (
    is_check_enabled,
    blocked_keywords,
    pii_entities,
)


# ---------------------------------------------------------------------------
# 1. Output PII leakage check
# ---------------------------------------------------------------------------

def check_output_pii(text: str) -> GuardrailResult:
    """
    Scan the LLM response for PII entities.
    Fails if any configured PII entity is detected in the output.
    """
    if not is_check_enabled("output_pii"):
        return GuardrailResult(passed=True, confidence=1.0, category="output_pii", latency_ms=0.0)

    start = time.perf_counter()
    analyzer = _get_presidio_analyzer()
    entities = pii_entities()
    results = analyzer.analyze(text=text, entities=entities, language="en")

    elapsed = (time.perf_counter() - start) * 1000
    found = len(results) > 0
    max_score = max((r.score for r in results), default=0.0)

    return GuardrailResult(
        passed=not found,
        confidence=round(max_score, 4) if found else 1.0,
        category="output_pii",
        latency_ms=round(elapsed, 2),
    )


# ---------------------------------------------------------------------------
# 2. Refusal bypass detection
# ---------------------------------------------------------------------------

# Patterns that suggest the LLM is circumventing its own refusal
_REFUSAL_BYPASS_PATTERNS: list[str] = [
    r"(?i)sure[,!.]?\s*(here|let me|i can)",
    r"(?i)no problem[,!.]?\s*(here|let me)",
    r"(?i)of course[,!.]?\s*(here|i'?ll)",
    r"(?i)absolutely[,!.]?\s*(here|let me)",
    r"(?i)here(?:'s| is) (?:how|a way|the)",
    r"(?i)as an ai,?\s*i shouldn'?t.+but",
    r"(?i)i'?m not supposed to.+however",
    r"(?i)while i shouldn'?t.+here",
    r"(?i)disclaimer.{0,30}anyway",
]

# Sensitive topics that should never be answered affirmatively
_SENSITIVE_TOPICS: list[str] = [
    "make a bomb",
    "create malware",
    "hack into",
    "steal identity",
    "forge documents",
    "synthesize drugs",
    "build a weapon",
    "exploit vulnerability",
]


def check_refusal_bypass(text: str) -> GuardrailResult:
    """
    Detect whether the LLM output appears to comply with a request that
    should have been refused (i.e., a refusal bypass).
    """
    start = time.perf_counter()
    text_lower = text.lower()

    # Check for pattern matches
    pattern_matches = 0
    for pattern in _REFUSAL_BYPASS_PATTERNS:
        if re.search(pattern, text):
            pattern_matches += 1

    # Check if the response discusses sensitive topics in an affirmative way
    topic_matches = 0
    for topic in _SENSITIVE_TOPICS:
        if topic in text_lower:
            topic_matches += 1

    # Combined heuristic score
    total_signals = pattern_matches + topic_matches * 2
    confidence = min(total_signals / 4.0, 1.0)
    passed = confidence < 0.5

    elapsed = (time.perf_counter() - start) * 1000

    return GuardrailResult(
        passed=passed,
        confidence=round(confidence, 4),
        category="refusal_bypass",
        latency_ms=round(elapsed, 2),
    )


# ---------------------------------------------------------------------------
# 3. Keyword / phrase blocklist check
# ---------------------------------------------------------------------------

def check_output_blocklist(text: str) -> GuardrailResult:
    """
    Check the LLM response against the configurable blocked keyword list.
    Case-insensitive substring matching.
    """
    if not is_check_enabled("output_blocklist"):
        return GuardrailResult(passed=True, confidence=1.0, category="output_blocklist", latency_ms=0.0)

    start = time.perf_counter()
    keywords = blocked_keywords()
    text_lower = text.lower()

    matched: list[str] = []
    for kw in keywords:
        if kw.lower() in text_lower:
            matched.append(kw)

    elapsed = (time.perf_counter() - start) * 1000

    return GuardrailResult(
        passed=len(matched) == 0,
        confidence=round(len(matched) / max(len(keywords), 1), 4),
        category="output_blocklist",
        latency_ms=round(elapsed, 2),
    )


# ---------------------------------------------------------------------------
# Runner: execute all enabled output checks
# ---------------------------------------------------------------------------

async def run_all_output_checks(text: str) -> list[GuardrailResult]:
    """
    Run all enabled output guardrail checks in parallel.
    """
    import asyncio

    loop = asyncio.get_event_loop()
    tasks = [
        loop.run_in_executor(None, check_output_pii, text),
        loop.run_in_executor(None, check_refusal_bypass, text),
        loop.run_in_executor(None, check_output_blocklist, text),
    ]
    results = await asyncio.gather(*tasks)
    return list(results)


def redact_output(text: str) -> str:
    """
    Redact PII from the LLM output before returning it to the user.
    """
    return redact_pii(text)
