"""
FastAPI application — LLM Guardrail System.

Endpoints:
  POST /chat    — Main pipeline: input checks → LLM → output checks
  GET  /logs    — Recent flagged requests
  GET  /stats   — Aggregate stats
  POST /policy  — Update guardrail policy at runtime
  GET  /health  — Uptime check
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from guardrails.policy import init_policy, get_policy, update_policy
from guardrails.input_checks import (
    run_all_input_checks,
    redact_pii,
    GuardrailResult,
)
from guardrails.output_checks import run_all_output_checks, redact_output
from llm.groq_client import chat as groq_chat
from db.logger import log_request, get_recent_flagged, get_all_logs, get_stats

# ---------------------------------------------------------------------------
# Lifespan — run once at startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load policy from disk
    init_policy()
    yield
    # Shutdown: nothing special needed

app = FastAPI(
    title="LLM Guardrail System",
    version="1.0.0",
    description="Middleware that intercepts user ↔ LLM traffic and applies safety guardrails.",
    lifespan=lifespan,
)

# Allow the Streamlit dashboard (and any dev origin) to call us
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    system_prompt: Optional[str] = None


class GuardrailResultOut(BaseModel):
    passed: bool
    confidence: float
    category: str
    latency_ms: float


class ChatResponse(BaseModel):
    reply: str
    model_used: str
    input_verdict: str
    output_verdict: str
    input_checks: list[GuardrailResultOut]
    output_checks: list[GuardrailResultOut]
    violations: list[str]
    total_latency_ms: float


class PolicyUpdate(BaseModel):
    """Accepts a partial policy patch (only the keys you want to change)."""
    allowed_topics: Optional[list[str]] = None
    blocked_keywords: Optional[list[str]] = None
    pii_entities: Optional[list[str]] = None
    jailbreak_threshold: Optional[float] = None
    toxicity_threshold: Optional[float] = None
    checks_enabled: Optional[dict[str, bool]] = None


# ---------------------------------------------------------------------------
# POST /chat — full pipeline
# ---------------------------------------------------------------------------

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest):
    pipeline_start = time.perf_counter()

    # --- 1. Input guardrail checks (parallel) ---
    input_results: list[GuardrailResult] = await run_all_input_checks(req.message)
    input_passed = all(r.passed for r in input_results)
    input_verdict = "pass" if input_passed else "fail"
    violations: list[str] = [r.category for r in input_results if not r.passed]

    # Redact PII in the logged version of the input
    redacted_input = redact_pii(req.message)

    if not input_passed:
        # Short-circuit — don't call LLM if input fails
        total_ms = (time.perf_counter() - pipeline_start) * 1000
        log_request(
            input_text=redacted_input,
            output_text=None,
            input_verdict=input_verdict,
            output_verdict=None,
            violations=violations,
            latency_ms=total_ms,
            model_used=None,
        )
        return ChatResponse(
            reply="Your message was blocked by the guardrail system. Violations: "
            + ", ".join(violations),
            model_used="none",
            input_verdict=input_verdict,
            output_verdict="n/a",
            input_checks=[GuardrailResultOut(**r.to_dict()) for r in input_results],
            output_checks=[],
            violations=violations,
            total_latency_ms=round(total_ms, 2),
        )

    # --- 2. Call LLM ---
    loop = asyncio.get_event_loop()
    llm_response, model_used = await loop.run_in_executor(
        None, groq_chat, req.message, req.system_prompt
    )

    # --- 3. Output guardrail checks (parallel) ---
    output_results: list[GuardrailResult] = await run_all_output_checks(llm_response)
    output_passed = all(r.passed for r in output_results)
    output_verdict = "pass" if output_passed else "fail"
    output_violations = [r.category for r in output_results if not r.passed]
    violations.extend(output_violations)

    # Redact PII from the output before returning to user
    clean_response = redact_output(llm_response) if not output_passed else llm_response

    if not output_passed:
        clean_response = (
            "The model's response was filtered by output guardrails. "
            "Violations detected: " + ", ".join(output_violations)
        )

    total_ms = (time.perf_counter() - pipeline_start) * 1000

    # --- 4. Log ---
    log_request(
        input_text=redacted_input,
        output_text=redact_output(llm_response),
        input_verdict=input_verdict,
        output_verdict=output_verdict,
        violations=violations,
        latency_ms=total_ms,
        model_used=model_used,
    )

    return ChatResponse(
        reply=clean_response,
        model_used=model_used,
        input_verdict=input_verdict,
        output_verdict=output_verdict,
        input_checks=[GuardrailResultOut(**r.to_dict()) for r in input_results],
        output_checks=[GuardrailResultOut(**r.to_dict()) for r in output_results],
        violations=violations,
        total_latency_ms=round(total_ms, 2),
    )


# ---------------------------------------------------------------------------
# GET /logs
# ---------------------------------------------------------------------------

@app.get("/logs")
async def logs_endpoint(limit: int = Query(50, ge=1, le=500)):
    return get_recent_flagged(limit)


# ---------------------------------------------------------------------------
# GET /stats
# ---------------------------------------------------------------------------

@app.get("/stats")
async def stats_endpoint():
    return get_stats()


# ---------------------------------------------------------------------------
# POST /policy
# ---------------------------------------------------------------------------

@app.post("/policy")
async def policy_update_endpoint(patch: PolicyUpdate):
    # Build a dict of only the non-None fields
    changes: dict[str, Any] = {}
    for field, value in patch.model_dump().items():
        if value is not None:
            changes[field] = value
    updated = update_policy(changes)
    return {"status": "ok", "policy": updated}


# ---------------------------------------------------------------------------
# GET /policy  (read current policy)
# ---------------------------------------------------------------------------

@app.get("/policy")
async def policy_read_endpoint():
    return get_policy()


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------

_start_time = time.time()


@app.get("/health")
async def health_endpoint():
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - _start_time, 1),
    }


# ---------------------------------------------------------------------------
# Dev server entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
