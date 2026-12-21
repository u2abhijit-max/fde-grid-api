# ... existing code ...
- Day 5: Live Fault Telemetry + SOP RAG cross-referencing (/faults/ai-report &
         /faults/{fault_id}/sop-guidance)
- Day 6: Multi-Tool Gemini AI Copilot with live SQLite & SOP RAG tool calling (/agent/chat)
- Day 7: Prompt-Injection Guardrails, Live Cost/Latency Observability & 10-Case Eval Suite
"""

import io
# ... existing code ...
from rag_engine import (
    answer_sop_query,
    get_index_status,
    rebuild_sop_index,
    retrieve_sop_context_for_faults,
)
from agent_engine import run_grid_copilot
from evals import get_eval_cases, run_eval_suite
from guardrails import check_prompt_guardrails, get_observability_metrics, record_ai_event

# ==============================================================================
# CONFIGURATION & DATABASE SETUP
# ... existing code ...
app = FastAPI(
    title="400kV EHV Substation Fault Analytics & RAG API",
    description="Production FDE API for substation fault telemetry, structured AI handovers, SOP RAG, multi-tool Copilot, guardrails & evals.",
    version="7.0.0",
    lifespan=lifespan,
)
# ... existing code ...
@app.get("/")
def health_check(db: Session = Depends(get_db)):
    """Service health and operational status summary."""
    return {
        "status": "online",
        "version": "7.0.0",
        "service": "400kV EHV Substation Fault Analytics & RAG API",
        "fault_records_count": db.query(FaultRecord).count(),
        "sop_index": get_index_status(),
    }
# ... existing code ...
                if not response.text:
                    raise RuntimeError("Empty JSON response returned by Gemini.")
                parsed = ShiftHandoverReport.model_validate_json(response.text)
                formatted_md = _format_handover_markdown(parsed)
                elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
                meta = getattr(response, "usage_metadata", None)
                usage = {
                    "prompt_tokens": int(getattr(meta, "prompt_token_count", 0) or 0) if meta else 0,
                    "output_tokens": int(getattr(meta, "candidates_token_count", 0) or 0) if meta else 0,
                    "total_tokens": int(getattr(meta, "total_token_count", 0) or 0) if meta else 0,
                }
                telemetry = record_ai_event(
                    endpoint="/faults/ai-report",
                    latency_ms=elapsed_ms,
                    model_used=model_name,
                    prompt_tokens=usage["prompt_tokens"],
                    output_tokens=usage["output_tokens"],
                    total_tokens=usage["total_tokens"],
                    grounded=len(sop_chunks) > 0,
                )
                return {
                    "model_used": model_name,
                    "rag_enabled": len(sop_chunks) > 0,
                    "retrieval_mode": retrieval_mode,
                    "latency_ms": elapsed_ms,
                    "token_usage": usage,
                    "estimated_cost_usd": telemetry["estimated_cost_usd"],
                    "total_events": len(records),
                    "sop_citations": parsed.sop_citations,
# ... existing code ...
def _handle_sop_query(question: str, top_k: int, ansi_code: Optional[str]) -> dict:
    """Shared Day 4 + Day 7 handler applying prompt guardrails & observability logging."""
    started_at = time.perf_counter()
    guard = check_prompt_guardrails(question)
    if not guard.allowed:
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
        record_ai_event(
            endpoint="/sop/query",
            latency_ms=elapsed_ms,
            guardrail_blocked=True,
            risk_category=guard.risk_category,
            grounded=False,
            status="blocked",
        )
        return {
            "question": question,
            "grounded": False,
            "guardrail_blocked": True,
            "risk_category": guard.risk_category,
            "matched_rule": guard.matched_rule,
            "answer": guard.safe_refusal,
            "cited_sections": [],
            "safety_warning": guard.safe_refusal,
            "retrieval_mode": "guardrail_blocked",
            "model_used": None,
            "latency_ms": elapsed_ms,
            "token_usage": {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "estimated_cost_usd": 0.0,
            "sources": [],
        }

    result = answer_sop_query(
        question=question,
        sop_path=SOP_FILE_PATH,
        top_k=top_k,
        ansi_code=ansi_code,
    )
    usage = result.get("token_usage") or {}
    telemetry = record_ai_event(
        endpoint="/sop/query",
        latency_ms=result.get("latency_ms", 0.0),
        model_used=result.get("model_used"),
        prompt_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
        grounded=result.get("grounded"),
    )
    result["guardrail_blocked"] = False
    result["estimated_cost_usd"] = telemetry["estimated_cost_usd"]
    return result


@app.get("/sop/query")
def query_sop_get(
    question: str = Query(..., min_length=3, description="Protection or switching SOP question"),
    top_k: int = Query(default=3, ge=1, le=8),
    ansi_code: Optional[str] = Query(
        default=None,
        description="Optional ANSI protection code filter (e.g., 87T, 21, 50BF, 79)",
    ),
):
    """Answer an EHV substation SOP question with strict [SOP-X.Y] citations & input guardrails."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    try:
        return _handle_sop_query(question=question, top_k=top_k, ansi_code=ansi_code)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP RAG query failed: {str(exc)}")


@app.post("/sop/query")
def query_sop_post(payload: SOPQueryRequest):
    """Answer an EHV substation SOP question with strict [SOP-X.Y] citations & input guardrails."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    try:
        return _handle_sop_query(
            question=payload.question,
            top_k=payload.top_k,
            ansi_code=payload.ansi_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP RAG query failed: {str(exc)}")


# ==============================================================================
# MULTI-TOOL AI AGENT / COPILOT ENDPOINTS (DAY 6 + DAY 7 GUARDRAILS)
# ==============================================================================
def _handle_agent_chat(
    message: str,
    db: Session,
    history: Optional[list[dict[str, str]]] = None,
) -> dict:
    """Shared Day 6 + Day 7 Copilot handler with pre-LLM guardrails & telemetry logging."""
    started_at = time.perf_counter()
    guard = check_prompt_guardrails(message)
    if not guard.allowed:
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
        record_ai_event(
            endpoint="/agent/chat",
            latency_ms=elapsed_ms,
            guardrail_blocked=True,
            risk_category=guard.risk_category,
            status="blocked",
        )
        return {
            "question": message,
            "answer": guard.safe_refusal,
            "guardrail_blocked": True,
            "risk_category": guard.risk_category,
            "matched_rule": guard.matched_rule,
            "tools_called": [],
            "tool_trace": [],
            "retrieved_sop_sections": [],
            "model_used": None,
            "latency_ms": elapsed_ms,
            "token_usage": {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            "estimated_cost_usd": 0.0,
        }

    result = run_grid_copilot(
        message=message,
        db=db,
        fault_model=FaultRecord,
        sop_path=SOP_FILE_PATH,
        history=history,
    )
    usage = result.get("token_usage") or {}
    telemetry = record_ai_event(
        endpoint="/agent/chat",
        latency_ms=result.get("latency_ms", 0.0),
        model_used=result.get("model_used"),
        prompt_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        total_tokens=usage.get("total_tokens", 0),
        tools_called=result.get("tools_called", []),
    )
    result["guardrail_blocked"] = False
    result["estimated_cost_usd"] = telemetry["estimated_cost_usd"]
    return result


@app.get("/agent/chat")
def agent_chat_get(
    message: str = Query(..., min_length=2, description="Engineer question for the Multi-Tool Copilot"),
    db: Session = Depends(get_db),
):
    """Day 6/7 Multi-Tool Copilot (GET for quick browser verification)."""
    try:
        return _handle_agent_chat(message=message, db=db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(exc)}")


@app.post("/agent/chat")
def agent_chat_post(payload: AgentChatRequest, db: Session = Depends(get_db)):
    """Day 6/7 Multi-Tool Copilot (POST JSON with optional conversation history)."""
    try:
        return _handle_agent_chat(message=payload.message, db=db, history=payload.history)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(exc)}")


# ==============================================================================
# DAY 7: AUTOMATED EVAL SUITE & COST/LATENCY OBSERVABILITY ENDPOINTS
# ==============================================================================
@app.get("/metrics/observability")
def observability_metrics():
    """Live latency (avg & p95), token counts, guardrail blocks, and USD unit economics."""
    return get_observability_metrics()


@app.get("/evals/cases")
def list_eval_cases():
    """List the 10 golden FDE test cases without invoking LLMs."""
    cases = get_eval_cases()
    return {"total_cases": len(cases), "cases": cases}


@app.get("/evals/run")
@app.post("/evals/run")
def execute_eval_suite(
    mode: Literal["fast", "full"] = Query(
        default="fast",
        description="'fast' runs deterministic guardrails + retrieval checks (~1s); 'full' runs all 10 live LLM/RAG/Agent tests.",
    ),
    category: Optional[str] = Query(
        default=None,
        description="Optional filter: guardrails, rag_grounding, hallucination_refusal, agent_tools",
    ),
    db: Session = Depends(get_db),
):
    """Run the 10-case automated FDE evaluation suite against live SOPs and SQLite."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    try:
        return run_eval_suite(
            sop_path=SOP_FILE_PATH,
            db=db,
            fault_model=FaultRecord,
            mode=mode,
            category=category,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Eval suite execution failed: {str(exc)}")
