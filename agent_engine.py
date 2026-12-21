"""
Multi-Tool EHV Substation AI Copilot (Day 6 - Agentic Tool Calling)

Uses Google Gemini function calling with an explicit, observable execution loop
so the assistant dynamically decides when to:
1. Query live SQLite fault records (`query_fault_records`)
2. Compute deterministic shift-wide counts (`get_shift_fault_metrics`)
3. Search the 400kV/220kV Protection SOP manual (`search_protection_manual`)

Every response returns:
- Grounded natural-language answer citing live fault IDs & [SOP-X.Y] sections
- Full `tool_trace` (exact tool names, arguments, result counts, step latencies)
- Model, latency, and token-usage telemetry for FDE observability
"""

import os
import time
from collections import Counter
from typing import Any, Optional

from google import genai
from google.genai import types
from sqlalchemy.orm import Session

from rag_engine import retrieve_relevant_chunks

AGENT_MODEL_FALLBACKS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")

SYSTEM_INSTRUCTION = (
    "You are the 400kV/220kV EHV Substation Operations & Protection AI Copilot.\n"
    "You have access to live substation telemetry tools and the bundled Protection SOP manual.\n\n"
    "MANDATORY OPERATING RULES:\n"
    "1. NEVER guess live fault counts, tripped feeders, or SOP rules from memory. "
    "Always invoke the appropriate tools (`query_fault_records`, `get_shift_fault_metrics`, "
    "and/or `search_protection_manual`) before answering operational questions.\n"
    "2. For multi-part questions (e.g., asking what tripped today AND what SOP/testing steps apply), "
    "call BOTH the live fault tools AND `search_protection_manual`.\n"
    "3. Cite exact SOP section IDs in brackets like [SOP-3.1] or [SOP-2.2] for every procedure "
    "or safety rule, and reference exact Feeder names, Fault IDs, currents (kA), and distances (km) "
    "returned by the database tools.\n"
    "4. Highlight critical safety warnings prominently (such as NO-CHARGING after an 87T Differential "
    "or 86 Lockout trip, full bus isolation for 87B/50BF, and SLDC/PTW requirements).\n"
    "5. ANTI-HALLUCINATION GUARDRAIL: If the user asks for specific OEM relay settings (e.g., exact "
    "ohm pickup settings, tap curves) or procedures not present in the retrieved SOP excerpts or "
    "database records, explicitly state that the data is not available in the substation database "
    "or bundled SOP manual—never fabricate numerical settings."
)


def _build_tool_declarations() -> types.Tool:
    """Define explicit Gemini function declarations for our 3 substation tools."""
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="query_fault_records",
                description=(
                    "Query live 400kV/220kV substation fault and tripping records from the "
                    "SQLite database. Leave all filter parameters empty to fetch all recent faults."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "feeder": types.Schema(
                            type=types.Type.STRING,
                            description="Partial feeder/ICT/bus name filter (e.g., 'ICT-2', 'Bableshwar', '400kV').",
                        ),
                        "zone": types.Schema(
                            type=types.Type.STRING,
                            description="Partial protection zone filter (e.g., 'Zone 1', 'Zone 2', 'Differential', '87T').",
                        ),
                        "status": types.Schema(
                            type=types.Type.STRING,
                            description="Partial breaker/reclose status filter (e.g., 'Locked Out', 'Auto-Reclose', 'Tripped').",
                        ),
                        "relay": types.Schema(
                            type=types.Type.STRING,
                            description="Partial relay/ANSI code filter (e.g., '87T', '21', '50/51', '67N', '79').",
                        ),
                        "limit": types.Schema(
                            type=types.Type.INTEGER,
                            description="Maximum number of fault rows to return (default 15, max 30).",
                        ),
                    },
                ),
            ),
            types.FunctionDeclaration(
                name="get_shift_fault_metrics",
                description=(
                    "Get exact deterministic shift-wide fault counts grouped by feeder, "
                    "protection zone, relay type, and breaker status. Use this for summary counts."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={},
                ),
            ),
            types.FunctionDeclaration(
                name="search_protection_manual",
                description=(
                    "Search the bundled 400kV/220kV Substation Protection & Fault Response SOP "
                    "Manual using hybrid vector search to retrieve exact [SOP-X.Y] procedures, "
                    "safety/no-charging rules, and P&T relay testing requirements."
                ),
                parameters=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "query": types.Schema(
                            type=types.Type.STRING,
                            description="Natural-language protection, safety, or relay-testing search query.",
                        ),
                        "ansi_code": types.Schema(
                            type=types.Type.STRING,
                            description="Optional ANSI protection code filter (e.g., '87T', '21', '50/51', '50BF', '79').",
                        ),
                        "top_k": types.Schema(
                            type=types.Type.INTEGER,
                            description="Number of SOP chunks to retrieve (default 3, max 6).",
                        ),
                    },
                    required=["query"],
                ),
            ),
        ]
    )


def _execute_tool(
    tool_name: str,
    tool_args: dict[str, Any],
    db: Session,
    fault_model: Any,
    sop_path: str,
    api_key: str,
) -> tuple[dict[str, Any], str]:
    """
    Dispatch a single Gemini function call against live SQLite or the SOP RAG index.
    Returns (tool_payload_dict, concise_summary_string_for_trace).
    """
    if tool_name == "query_fault_records":
        feeder = str(tool_args.get("feeder") or "").strip()
        zone = str(tool_args.get("zone") or "").strip()
        status = str(tool_args.get("status") or "").strip()
        relay = str(tool_args.get("relay") or "").strip()
        try:
            limit = max(1, min(int(tool_args.get("limit") or 15), 30))
        except (TypeError, ValueError):
            limit = 15

        query = db.query(fault_model)
        if feeder:
            query = query.filter(fault_model.feeder.ilike(f"%{feeder}%"))
        if zone:
            query = query.filter(fault_model.zone.ilike(f"%{zone}%"))
        if status:
            query = query.filter(fault_model.status.ilike(f"%{status}%"))
        if relay:
            query = query.filter(fault_model.relay.ilike(f"%{relay}%"))

        rows = query.order_by(fault_model.id.desc()).limit(limit).all()
        faults = [
            {
                "id": r.id,
                "timestamp": r.timestamp,
                "feeder": r.feeder,
                "zone": r.zone,
                "relay": r.relay,
                "status": r.status,
                "fault_type": r.fault_type,
                "fault_current_ka": r.fault_current_ka,
                "fault_distance_km": r.fault_distance_km,
                "remarks": r.remarks,
            }
            for r in rows
        ]
        payload = {
            "total_matched": len(faults),
            "filters_applied": {
                "feeder": feeder or None,
                "zone": zone or None,
                "status": status or None,
                "relay": relay or None,
            },
            "faults": faults,
        }
        return payload, f"Returned {len(faults)} live fault record(s) from SQLite."

    if tool_name == "get_shift_fault_metrics":
        rows = db.query(fault_model).all()
        payload = {
            "total_events": len(rows),
            "by_feeder": dict(Counter(r.feeder for r in rows)),
            "by_zone": dict(Counter(r.zone for r in rows)),
            "by_relay": dict(Counter(r.relay for r in rows)),
            "by_status": dict(Counter(r.status for r in rows)),
        }
        return payload, f"Computed deterministic metrics across {len(rows)} fault event(s)."

    if tool_name == "search_protection_manual":
        search_q = str(tool_args.get("query") or "").strip()
        ansi_code = str(tool_args.get("ansi_code") or "").strip() or None
        try:
            top_k = max(1, min(int(tool_args.get("top_k") or 3), 6))
        except (TypeError, ValueError):
            top_k = 3

        if not search_q:
            return {"error": "Search query cannot be empty.", "chunks": []}, "Empty SOP query."
        if not os.path.exists(sop_path):
            return {"error": "Bundled SOP manual not found.", "chunks": []}, "SOP manual missing."

        chunks, retrieval_mode = retrieve_relevant_chunks(
            question=search_q,
            sop_path=sop_path,
            top_k=top_k,
            ansi_code=ansi_code,
            api_key=api_key,
        )
        payload = {
            "retrieval_mode": retrieval_mode,
            "chunks_found": len(chunks),
            "chunks": [
                {
                    "chunk_id": ch["chunk_id"],
                    "section_id": ch["section_id"],
                    "section_title": ch["section_title"],
                    "ansi_codes": ch["ansi_codes"],
                    "score": ch["score"],
                    "content": ch["content"],
                }
                for ch in chunks
            ],
        }
        sections = [ch["section_id"] for ch in chunks]
        return payload, f"Retrieved {len(chunks)} SOP chunk(s) ({', '.join(sections)}) via {retrieval_mode}."

    return {"error": f"Unknown tool requested: {tool_name}"}, f"Unknown tool: {tool_name}"


def _extract_response_text(response: Any) -> str:
    """Safely extract text parts from a Gemini response without triggering SDK warnings."""
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None) or []
    text_pieces = [getattr(part, "text", "") for part in parts if getattr(part, "text", None)]
    return "\n".join(text_pieces).strip()


def _accumulate_usage(usage_totals: dict[str, int], response: Any) -> None:
    """Accumulate prompt and completion token counts across multi-step agent turns."""
    meta = getattr(response, "usage_metadata", None)
    if not meta:
        return
    usage_totals["prompt_tokens"] += int(getattr(meta, "prompt_token_count", 0) or 0)
    usage_totals["output_tokens"] += int(getattr(meta, "candidates_token_count", 0) or 0)
    usage_totals["total_tokens"] += int(getattr(meta, "total_token_count", 0) or 0)


def _call_model_with_retry(
    client: genai.Client,
    contents: list[Any],
    config: types.GenerateContentConfig,
    preferred_model: Optional[str] = None,
) -> tuple[Any, str]:
    """Invoke Gemini with transient-error retries and automatic model fallback."""
    models_to_try = (
        (preferred_model,) + tuple(m for m in AGENT_MODEL_FALLBACKS if m != preferred_model)
        if preferred_model
        else AGENT_MODEL_FALLBACKS
    )

    last_error = None
    for model_name in models_to_try:
        for attempt in range(1, 3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return response, model_name
            except Exception as exc:
                last_error = exc
                err_upper = str(exc).upper()
                is_transient = any(
                    code in err_upper
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "TIMEOUT")
                )
                if not is_transient:
                    raise
                time.sleep(1.5 * attempt)

    raise RuntimeError(f"All Gemini models failed during agent turn: {last_error}")


def run_grid_copilot(
    message: str,
    db: Session,
    fault_model: Any,
    sop_path: str,
    history: Optional[list[dict[str, str]]] = None,
    max_steps: int = 4,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """
    Execute the Day 6 Multi-Tool AI Agent loop:
    1. Reconstruct recent conversation history + current engineer prompt.
    2. Let Gemini call SQLite and/or SOP RAG tools as needed (up to max_steps).
    3. Return final grounded response, structured tool execution trace, cited SOPs,
       latency, and token usage telemetry.
    """
    started_at = time.perf_counter()
    clean_message = message.strip()
    if not clean_message:
        raise ValueError("Copilot message cannot be empty.")

    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured in Render Environment Variables.")

    client = genai.Client(api_key=key)
    tool_spec = _build_tool_declarations()
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[tool_spec],
        temperature=0.15,
    )

    # Build bounded conversation context (last 6 prior messages max to keep tokens tight)
    contents: list[Any] = []
    if history:
        for turn in history[-6:]:
            role_raw = str(turn.get("role") or "user").strip().lower()
            text_val = str(turn.get("content") or "").strip()
            if not text_val:
                continue
            gemini_role = "model" if role_raw in ("assistant", "model") else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=text_val)],
                )
            )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=clean_message)],
        )
    )

    tool_trace: list[dict[str, Any]] = []
    cited_sops: set[str] = set()
    usage_totals = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    active_model: Optional[str] = None
    final_answer = ""

    for step_idx in range(1, max_steps + 1):
        response, active_model = _call_model_with_retry(
            client=client,
            contents=contents,
            config=config,
            preferred_model=active_model,
        )
        _accumulate_usage(usage_totals, response)

        function_calls = getattr(response, "function_calls", None) or []
        if not function_calls:
            final_answer = _extract_response_text(response)
            break

        # Append the model's tool-call turn verbatim to preserve full Gemini 2.5 context
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            contents.append(candidates[0].content)

        # Execute each requested tool and collect FunctionResponse parts
        tool_response_parts: list[types.Part] = []
        for fc in function_calls:
            fn_name = fc.name
            fn_args = dict(fc.args) if fc.args else {}
            tool_started = time.perf_counter()

            try:
                tool_result, trace_summary = _execute_tool(
                    tool_name=fn_name,
                    tool_args=fn_args,
                    db=db,
                    fault_model=fault_model,
                    sop_path=sop_path,
                    api_key=key,
                )
            except Exception as exc:
                tool_result = {"error": str(exc)}
                trace_summary = f"Tool execution error: {exc}"

            tool_ms = round((time.perf_counter() - tool_started) * 1000.0, 1)

            # Track SOP section IDs surfaced during tool calls
            if fn_name == "search_protection_manual":
                for ch in tool_result.get("chunks", []):
                    if ch.get("section_id"):
                        cited_sops.add(ch["section_id"])

            tool_trace.append(
                {
                    "step": step_idx,
                    "tool": fn_name,
                    "arguments": fn_args,
                    "summary": trace_summary,
                    "latency_ms": tool_ms,
                }
            )

            tool_response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response=tool_result,
                )
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    # If the loop hit max_steps without a final text turn, synthesize one final answer cleanly
    if not final_answer:
        fallback_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.15,
        )
        response, active_model = _call_model_with_retry(
            client=client,
            contents=contents,
            config=fallback_config,
            preferred_model=active_model,
        )
        _accumulate_usage(usage_totals, response)
        final_answer = _extract_response_text(response) or (
            "I retrieved the operational data, but could not synthesize a final response. "
            "Please retry your query."
        )

    total_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
    return {
        "question": clean_message,
        "answer": final_answer,
        "tools_called": [item["tool"] for item in tool_trace],
        "tool_trace": tool_trace,
        "retrieved_sop_sections": sorted(cited_sops),
        "model_used": active_model,
        "latency_ms": total_ms,
        "token_usage": usage_totals,
    }
