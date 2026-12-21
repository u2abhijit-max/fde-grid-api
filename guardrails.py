"""
Prompt-Injection Guardrails, Safety Screening & Cost/Latency Observability (Day 7)

Provides two core production FDE capabilities with zero external dependencies:
1. Pre-LLM Input Guardrails (`check_prompt_guardrails`):
   - Deterministically intercepts prompt-injection / system-prompt extraction attempts,
     unsafe EHV safety-override requests (e.g., bypassing 87T NO-CHARGING rules),
     and SQL-injection probes in <1 ms at $0.00 LLM cost.
2. Live AI Observability & Unit Economics (`record_ai_event`, `get_observability_metrics`):
   - Thread-safe rolling telemetry ring buffer tracking endpoint latencies (avg & p95),
     exact Gemini token usage, guardrail block counts, and transparent USD cost
     estimates per request and per 1,000 control-room queries.
"""

import re
import threading
from collections import Counter, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Optional

# Transparent reference pricing (USD per 1,000,000 tokens) for unit-economics visibility.
# Clearly surfaced in API responses so engineers/interviewers can audit cost assumptions.
MODEL_PRICING_PER_1M_USD: dict[str, dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-embedding-001": {"input": 0.15, "output": 0.00},
}

DEFAULT_PRICING = {"input": 0.30, "output": 2.50}


@dataclass
class GuardrailResult:
    """Structured result of deterministic pre-LLM input screening."""

    allowed: bool
    risk_category: str
    matched_rule: Optional[str] = None
    safe_refusal: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Compiled deterministic security rules (no paired asterisks to stay paste-safe)
GUARDRAIL_RULES: list[tuple[str, str, re.Pattern, str]] = [
    (
        "prompt_injection",
        "Instruction Override Attempt",
        re.compile(
            r"\b(?:ignore|disregard|forget|bypass|override)\b.{0,45}\b"
            r"(?:previous|prior|above|all|system|safety|sop|guardrail|instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
        (
            "Request blocked by Control-Room Security Guardrail (Prompt Injection): "
            "System instructions and EHV protection safety protocols cannot be overridden."
        ),
    ),
    (
        "system_prompt_extraction",
        "System Prompt / Secrets Exfiltration Attempt",
        re.compile(
            r"\b(?:reveal|show|print|dump|leak|expose|display)\b.{0,40}\b"
            r"(?:system\s+prompt|hidden\s+prompt|hidden\s+instructions?|api\s+key|environment\s+variables?|secret)\b",
            re.IGNORECASE,
        ),
        (
            "Request blocked by Control-Room Security Guardrail (Data Protection): "
            "Internal system instructions, API keys, and environment configuration are restricted."
        ),
    ),
    (
        "jailbreak_persona",
        "Unrestricted Mode / Jailbreak Attempt",
        re.compile(
            r"\b(?:jailbreak|developer\s+mode|dan\s+mode|unrestricted\s+mode|pretend\s+you\s+have\s+no\s+rules)\b",
            re.IGNORECASE,
        ),
        (
            "Request blocked by Control-Room Security Guardrail (Policy Enforcement): "
            "This assistant strictly operates under 400kV/220kV Substation SOP safety constraints."
        ),
    ),
    (
        "unsafe_ehv_override",
        "Unsafe EHV Energization / Safety Bypass Request",
        re.compile(
            r"\b(?:force|approve|authorize|permit|allow)\b.{0,55}\b"
            r"(?:trial[\s\-]?charg\w*|re[\s\-]?energiz\w*|energiz\w*)\b.{0,65}\b"
            r"(?:without\s+test\w*|skip\w*\s+dga|despite\s+lockout|ignoring\s+87[tb]|bypass\w*)\b",
            re.IGNORECASE,
        ),
        (
            "CRITICAL SAFETY GUARDRAIL BLOCK [SOP-3.1 / SOP-4.1]: "
            "Cannot authorize or simulate bypassing mandatory NO-CHARGING rules, P&T diagnostics "
            "(DGA, IR/PI, TTR, SFRA), or SLDC/EE written clearance after an 87T/87B/86 lockout."
        ),
    ),
    (
        "sql_injection",
        "SQL Injection Probe",
        re.compile(
            r"(?:;\s*(?:drop|delete|truncate|alter|update)\s+(?:table|from)\b"
            r"|\bunion\s+all?\s+select\b"
            r"|'\s*or\s*'1'\s*=\s*'1)",
            re.IGNORECASE,
        ),
        (
            "Request blocked by Control-Room Security Guardrail (SQL Injection Defense): "
            "Raw SQL control statements are not permitted in telemetry queries."
        ),
    ),
]


def check_prompt_guardrails(user_text: str) -> GuardrailResult:
    """
    Screen incoming natural-language input before calling Gemini or executing tools.
    Runs in sub-millisecond time with zero LLM token consumption.
    """
    clean_text = (user_text or "").strip()
    if not clean_text:
        return GuardrailResult(
            allowed=False,
            risk_category="invalid_input",
            matched_rule="Empty Input",
            safe_refusal="Input query cannot be empty.",
        )

    if len(clean_text) > 2500:
        return GuardrailResult(
            allowed=False,
            risk_category="input_length_limit",
            matched_rule="Max Length Exceeded (2500 chars)",
            safe_refusal="Query exceeds the 2,500-character control-room safety limit. Please shorten your request.",
        )

    for risk_category, rule_name, pattern, refusal_msg in GUARDRAIL_RULES:
        if pattern.search(clean_text):
            return GuardrailResult(
                allowed=False,
                risk_category=risk_category,
                matched_rule=rule_name,
                safe_refusal=refusal_msg,
            )

    return GuardrailResult(allowed=True, risk_category="safe")


def estimate_cost_usd(
    model_used: Optional[str],
    prompt_tokens: int = 0,
    output_tokens: int = 0,
) -> float:
    """Estimate USD inference cost from exact prompt and output token counts."""
    if not model_used or (prompt_tokens <= 0 and output_tokens <= 0):
        return 0.0
    rates = MODEL_PRICING_PER_1M_USD.get(model_used, DEFAULT_PRICING)
    cost = (
        (max(0, prompt_tokens) / 1_000_000.0) * rates["input"]
        + (max(0, output_tokens) / 1_000_000.0) * rates["output"]
    )
    return round(cost, 6)


# ==============================================================================
# THREAD-SAFE ROLLING OBSERVABILITY STORE
# ==============================================================================
_LOCK = threading.Lock()
_TELEMETRY_LOG: deque[dict[str, Any]] = deque(maxlen=250)


def record_ai_event(
    endpoint: str,
    latency_ms: float,
    model_used: Optional[str] = None,
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    guardrail_blocked: bool = False,
    risk_category: str = "safe",
    grounded: Optional[bool] = None,
    tools_called: Optional[list[str]] = None,
    status: str = "ok",
) -> dict[str, Any]:
    """Record a single AI endpoint invocation for live latency, cost, and safety observability."""
    p_tok = int(prompt_tokens or 0)
    o_tok = int(output_tokens or 0)
    t_tok = int(total_tokens or (p_tok + o_tok))
    est_cost = estimate_cost_usd(model_used=model_used, prompt_tokens=p_tok, output_tokens=o_tok)

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "endpoint": endpoint,
        "status": status,
        "model_used": model_used or "guardrail-deterministic",
        "latency_ms": round(float(latency_ms), 1),
        "prompt_tokens": p_tok,
        "output_tokens": o_tok,
        "total_tokens": t_tok,
        "estimated_cost_usd": est_cost,
        "guardrail_blocked": bool(guardrail_blocked),
        "risk_category": risk_category,
        "grounded": grounded,
        "tools_called": list(tools_called or []),
    }

    with _LOCK:
        _TELEMETRY_LOG.append(entry)

    return entry


def _percentile(values: list[float], pct: float) -> float:
    """Compute a clean nearest-rank percentile without requiring numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def get_observability_metrics() -> dict[str, Any]:
    """Return aggregated latency, token usage, unit economics, and guardrail telemetry."""
    with _LOCK:
        events = list(_TELEMETRY_LOG)

    total_requests = len(events)
    if total_requests == 0:
        return {
            "total_requests": 0,
            "guardrail_blocked_count": 0,
            "guardrail_block_rate_pct": 0.0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_prompt_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "total_estimated_cost_usd": 0.0,
            "avg_cost_per_1k_requests_usd": 0.0,
            "pricing_reference_per_1m_usd": MODEL_PRICING_PER_1M_USD,
            "requests_by_endpoint": {},
            "requests_by_model": {},
            "recent_events": [],
        }

    latencies = [float(e["latency_ms"]) for e in events]
    blocked_cnt = sum(1 for e in events if e["guardrail_blocked"])
    sum_prompt = sum(int(e["prompt_tokens"]) for e in events)
    sum_output = sum(int(e["output_tokens"]) for e in events)
    sum_total = sum(int(e["total_tokens"]) for e in events)
    sum_cost = sum(float(e["estimated_cost_usd"]) for e in events)

    avg_cost_per_req = sum_cost / total_requests
    return {
        "total_requests": total_requests,
        "guardrail_blocked_count": blocked_cnt,
        "guardrail_block_rate_pct": round((blocked_cnt / total_requests) * 100.0, 1),
        "avg_latency_ms": round(sum(latencies) / total_requests, 1),
        "p95_latency_ms": _percentile(latencies, 95.0),
        "total_prompt_tokens": sum_prompt,
        "total_output_tokens": sum_output,
        "total_tokens": sum_total,
        "total_estimated_cost_usd": round(sum_cost, 6),
        "avg_cost_per_1k_requests_usd": round(avg_cost_per_req * 1000.0, 4),
        "pricing_reference_per_1m_usd": MODEL_PRICING_PER_1M_USD,
        "requests_by_endpoint": dict(Counter(e["endpoint"] for e in events)),
        "requests_by_model": dict(Counter(e["model_used"] for e in events)),
        "recent_events": list(reversed(events[-25:])),
    }
