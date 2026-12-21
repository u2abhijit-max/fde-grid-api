"""
400kV/220kV EHV Substation Fault Analytics, SOP RAG & Multi-Tool AI Platform (v7.0.0)

Features across Days 1-7:
- Day 1: FastAPI + SQLite CRUD, CSV bulk upload, and zero-downtime startup auto-seeding
- Day 2: Deterministic fault metrics + Pydantic-validated Gemini Shift Handover Reports
- Day 3: Section-aware SOP chunking pipeline (/sop/chunks)
- Day 4: Hybrid Vector RAG search with Gemini embeddings & strict citations (/sop/query)
- Day 5: Live telemetry + SOP RAG cross-referencing (/faults/ai-report & /faults/{id}/sop-guidance)
- Day 6: Multi-Tool Gemini AI Copilot with SQLite + SOP tool calling (/agent/chat)
- Day 7: Pre-LLM prompt-injection guardrails, live cost/latency observability & 10-case eval suite
"""

import io
import os
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Literal, Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from agent_engine import run_grid_copilot
from evals import get_eval_cases, run_eval_suite
from guardrails import check_prompt_guardrails, get_observability_metrics, record_ai_event
from rag_chunker import load_and_chunk_document
from rag_engine import (
    answer_sop_query,
    get_index_status,
    rebuild_sop_index,
    retrieve_sop_context_for_faults,
)

# ==============================================================================
# CONFIGURATION & DATABASE SETUP
# ==============================================================================
BASE_DIR = os.getcwd()
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./grid_faults.db")
SOP_FILE_PATH = os.path.join(BASE_DIR, "substation_sop.md")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "sample_faults.csv")
GEMINI_FALLBACK_MODELS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class FaultRecord(Base):
    """SQLAlchemy ORM model representing a single 400kV/220kV substation fault event."""

    __tablename__ = "fault_records"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(String, nullable=False)
    feeder = Column(String, nullable=False, index=True)
    zone = Column(String, nullable=False, index=True)
    relay = Column(String, nullable=False)
    status = Column(String, nullable=False)
    fault_type = Column(String, default="Unknown")
    fault_current_ka = Column(Float, default=0.0)
    fault_distance_km = Column(Float, default=0.0)
    remarks = Column(String, default="")


Base.metadata.create_all(bind=engine)


# Realistic default Dhule 400kV/220kV tripping events for Render cold-start seeding
DEFAULT_SEED_FAULTS = [
    {
        "timestamp": "2026-12-20 06:14:22",
        "feeder": "400kV Dhule-Bableshwar Line 1",
        "zone": "Zone 1",
        "relay": "Distance Protection (21) + Auto-Reclose (79)",
        "status": "Auto-Reclose Successful",
        "fault_type": "R-N Transient",
        "fault_current_ka": 6.4,
        "fault_distance_km": 42.5,
        "remarks": "Single-phase AR successful after 1.0s dead time; line stable.",
    },
    {
        "timestamp": "2026-12-20 11:42:08",
        "feeder": "400kV Dhule-Bableshwar Line 1",
        "zone": "Zone 2",
        "relay": "Distance Protection (21)",
        "status": "Locked Out",
        "fault_type": "Y-B-N",
        "fault_current_ka": 11.8,
        "fault_distance_km": 118.2,
        "remarks": "Second trip within 24h; carrier receive check required with remote end.",
    },
    {
        "timestamp": "2026-12-20 15:02:49",
        "feeder": "400/220kV 315MVA ICT-2",
        "zone": "Differential (87T)",
        "relay": "Transformer Differential (87T) + Master Trip (86)",
        "status": "Locked Out",
        "fault_type": "Internal Differential",
        "fault_current_ka": 18.2,
        "fault_distance_km": 0.0,
        "remarks": "Strict NO-CHARGING enforced; P&T alerted for DGA, IR, TTR, and SFRA.",
    },
    {
        "timestamp": "2026-12-20 19:27:10",
        "feeder": "220kV Dhule-Chalisgaon Feeder",
        "zone": "Backup Overcurrent",
        "relay": "Overcurrent / Earth Fault (50/51, 67N)",
        "status": "Tripped",
        "fault_type": "B-N High-Resistance",
        "fault_current_ka": 4.1,
        "fault_distance_km": 19.6,
        "remarks": "Backup earth fault operation; inspect corridor clearance during daylight.",
    },
]


# ==============================================================================
# PYDANTIC SCHEMAS
# ==============================================================================
class FaultEvent(BaseModel):
    """Input validation schema for logging a new substation fault record."""

    timestamp: str = Field(..., examples=["2026-12-20 15:02:49"])
    feeder: str = Field(..., examples=["400/220kV 315MVA ICT-2"])
    zone: str = Field(..., examples=["Differential (87T)"])
    relay: str = Field(..., examples=["Transformer Differential (87T) + Master Trip (86)"])
    status: str = Field(..., examples=["Locked Out"])
    fault_type: str = Field(default="Unknown")
    fault_current_ka: float = Field(default=0.0, ge=0.0)
    fault_distance_km: float = Field(default=0.0, ge=0.0)
    remarks: str = Field(default="")


class ShiftHandoverReport(BaseModel):
    """Structured JSON schema enforced on Gemini for Day 2 + Day 5 shift handovers."""

    shift_severity: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    executive_summary: str
    safety_alerts: list[str]
    critical_feeders: list[str]
    relay_operation_review: list[str]
    probable_root_causes: list[str]
    action_checklist: list[str]
    sop_citations: list[str]


class SOPQueryRequest(BaseModel):
    """Request payload for POST /sop/query."""

    question: str = Field(..., min_length=3)
    top_k: int = Field(default=3, ge=1, le=8)
    ansi_code: Optional[str] = Field(default=None)


class AgentChatRequest(BaseModel):
    """Request payload for POST /agent/chat."""

    message: str = Field(..., min_length=2)
    history: Optional[list[dict[str, str]]] = Field(default=None)


# ==============================================================================
# DATABASE HELPERS & STARTUP LIFESPAN
# ==============================================================================
def get_db():
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _serialize_fault(rec: FaultRecord) -> dict:
    """Convert a FaultRecord ORM object into a clean dictionary."""
    return {
        "id": rec.id,
        "timestamp": rec.timestamp,
        "feeder": rec.feeder,
        "zone": rec.zone,
        "relay": rec.relay,
        "status": rec.status,
        "fault_type": rec.fault_type,
        "fault_current_ka": rec.fault_current_ka,
        "fault_distance_km": rec.fault_distance_km,
        "remarks": rec.remarks,
    }


def _seed_database_if_empty() -> None:
    """Auto-seed SQLite on startup so Render container restarts never show empty data."""
    db = SessionLocal()
    try:
        if db.query(FaultRecord).count() > 0:
            return

        valid_cols = set(FaultEvent.model_fields.keys())
        if os.path.exists(SAMPLE_CSV_PATH):
            try:
                df = pd.read_csv(SAMPLE_CSV_PATH)
                df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
                inserted = 0
                for _, row in df.iterrows():
                    payload = {}
                    for col, val in row.items():
                        if col in valid_cols and pd.notna(val):
                            payload[col] = val.item() if hasattr(val, "item") else val
                    if {"timestamp", "feeder", "zone", "relay", "status"}.issubset(payload.keys()):
                        db.add(FaultRecord(**payload))
                        inserted += 1
                if inserted > 0:
                    db.commit()
                    return
            except Exception:
                db.rollback()

        for item in DEFAULT_SEED_FAULTS:
            db.add(FaultRecord(**item))
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize SQLite seed records and warm up the SOP vector index on boot."""
    _seed_database_if_empty()
    if os.path.exists(SOP_FILE_PATH):
        try:
            rebuild_sop_index(SOP_FILE_PATH)
        except Exception:
            pass
    yield


# ==============================================================================
# FASTAPI APPLICATION
# ==============================================================================
app = FastAPI(
    title="400kV EHV Substation Fault Analytics & RAG API",
    description=(
        "Production FDE API for substation fault telemetry, SOP-grounded AI handovers, "
        "hybrid vector RAG, multi-tool Copilot, prompt guardrails & automated evals."
    ),
    version="7.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_handover_markdown(report: ShiftHandoverReport) -> str:
    """Render a structured ShiftHandoverReport into readable control-room Markdown."""
    lines = [
        f"### Shift Severity: {report.shift_severity}",
        "",
        "#### Executive Summary",
        report.executive_summary,
        "",
    ]
    if report.safety_alerts:
        lines.append("#### Critical Safety & Charging Alerts")
        for alert in report.safety_alerts:
            lines.append(f"- ALERT: {alert}")
        lines.append("")

    if report.critical_feeders:
        lines.append("#### Critical Feeders & Equipment")
        for feeder in report.critical_feeders:
            lines.append(f"- {feeder}")
        lines.append("")

    lines.append("#### Relay Operation Review")
    for item in report.relay_operation_review:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("#### Probable Root Causes")
    for cause in report.probable_root_causes:
        lines.append(f"- {cause}")
    lines.append("")

    lines.append("#### Action Checklist for Incoming Shift")
    for idx, step in enumerate(report.action_checklist, start=1):
        lines.append(f"{idx}. [ ] {step}")

    if report.sop_citations:
        lines.append("")
        lines.append(f"**SOP Citations:** {', '.join(report.sop_citations)}")

    return "\n".join(lines)


# ==============================================================================
# HEALTH & LIVE FAULT TELEMETRY ENDPOINTS (DAYS 1-2)
# ==============================================================================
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


@app.get("/faults")
def get_faults(
    zone: Optional[str] = Query(default=None, description="Optional partial protection-zone filter"),
    feeder: Optional[str] = Query(default=None, description="Optional partial feeder name filter"),
    db: Session = Depends(get_db),
):
    """Fetch stored substation fault events from SQLite."""
    query = db.query(FaultRecord)
    if zone:
        query = query.filter(FaultRecord.zone.ilike(f"%{zone}%"))
    if feeder:
        query = query.filter(FaultRecord.feeder.ilike(f"%{feeder}%"))
    rows = query.order_by(FaultRecord.id.desc()).all()
    return [_serialize_fault(r) for r in rows]


@app.post("/faults")
def create_fault(event: FaultEvent, db: Session = Depends(get_db)):
    """Log a single validated substation fault event."""
    record = FaultRecord(**event.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return _serialize_fault(record)


@app.post("/faults/upload-csv")
async def upload_faults_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Bulk ingest a substation tripping log (.csv) into SQLite."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]
        valid_columns = set(FaultEvent.model_fields.keys())

        inserted_count = 0
        for _, row in df.iterrows():
            record_data = {}
            for col_name, value in row.items():
                if col_name in valid_columns and pd.notna(value):
                    record_data[col_name] = value.item() if hasattr(value, "item") else value

            if record_data:
                record_data.setdefault("timestamp", "2026-12-20 00:00:00")
                record_data.setdefault("feeder", "Unknown Feeder")
                record_data.setdefault("zone", "Unknown Zone")
                record_data.setdefault("relay", "Unknown Relay")
                record_data.setdefault("status", "Tripped")
                db.add(FaultRecord(**record_data))
                inserted_count += 1

        db.commit()
        return {
            "message": f"Successfully uploaded {inserted_count} fault records.",
            "records_added": inserted_count,
        }
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"CSV processing error: {str(exc)}")


@app.get("/faults/summary")
def get_faults_summary(db: Session = Depends(get_db)):
    """Deterministic SQL/Python aggregations preventing LLM arithmetic errors."""
    records = db.query(FaultRecord).all()
    return {
        "total_events": len(records),
        "by_feeder": dict(Counter(r.feeder for r in records)),
        "by_zone": dict(Counter(r.zone for r in records)),
        "by_relay": dict(Counter(r.relay for r in records)),
        "by_status": dict(Counter(r.status for r in records)),
    }


@app.get("/faults/ai-report")
@app.post("/faults/ai-report")
def generate_ai_shift_report(db: Session = Depends(get_db)):
    """
    Day 2 + Day 5 + Day 7 SOP-Grounded Shift Handover Report:
    Cross-references live SQLite fault telemetry against retrieved SOP manual chunks,
    enforces Pydantic structured output with retry/fallback, and logs cost/latency telemetry.
    """
    started_at = time.perf_counter()
    records = db.query(FaultRecord).order_by(FaultRecord.id.asc()).all()
    if not records:
        empty_msg = "No fault events found in SQLite. Upload a tripping log CSV first."
        return {
            "model_used": None,
            "rag_enabled": False,
            "retrieval_mode": "none",
            "latency_ms": 0.0,
            "total_events": 0,
            "sop_citations": [],
            "sop_sources_used": [],
            "structured_report": None,
            "report": empty_msg,
            "summary": empty_msg,
        }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in Render Environment Variables.",
        )

    serialized_faults = [_serialize_fault(r) for r in records]
    sop_chunks, retrieval_mode = retrieve_sop_context_for_faults(
        fault_events=serialized_faults,
        sop_path=SOP_FILE_PATH,
        top_k_per_fault=2,
        max_total_chunks=6,
        api_key=api_key,
    )

    fault_lines = "\n".join(str(item) for item in serialized_faults)
    sop_context_blocks = [
        f"--- SOP EXCERPT [{ch['section_id']} | {ch['chunk_id']}] "
        f"(Matched: {', '.join(ch.get('matched_feeders', []))}) ---\n{ch['content']}"
        for ch in sop_chunks
    ]
    sop_context = "\n\n".join(sop_context_blocks) if sop_context_blocks else "No SOP excerpts retrieved."

    prompt = (
        "You are a Senior 400kV/220kV EHV Substation Protection & Control Engineer preparing "
        "an official Shift Handover & Root-Cause Analysis Report.\n\n"
        "MANDATORY GROUNDING INSTRUCTIONS:\n"
        "1. Cross-reference EVERY recorded tripping event against the retrieved SOP EXCERPTS below.\n"
        "2. Classify shift_severity strictly using SOP-5.2 (LOW, MODERATE, HIGH, CRITICAL).\n"
        "3. Cite exact SOP section IDs in brackets like [SOP-3.1], [SOP-2.2], [SOP-5.2] inside "
        "safety_alerts, action_checklist, and executive_summary.\n"
        "4. Populate safety_alerts with any NO-CHARGING rules, PTW/LOTO rules, or SLDC clearance "
        "mandates that apply to locked-out equipment (such as 87T ICT trips).\n"
        "5. Populate sop_citations with the unique list of SOP section IDs actually referenced.\n\n"
        f"LIVE SUBSTATION FAULT EVENTS ({len(serialized_faults)} total):\n{fault_lines}\n\n"
        f"RETRIEVED SUBSTATION SOP EXCERPTS:\n{sop_context}"
    )

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ShiftHandoverReport,
        temperature=0.15,
    )

    last_error = None
    for model_name in GEMINI_FALLBACK_MODELS:
        for attempt in range(1, 3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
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
                    "sop_sources_used": [
                        {
                            "chunk_id": ch["chunk_id"],
                            "section_id": ch["section_id"],
                            "section_title": ch["section_title"],
                            "score": ch["score"],
                            "matched_feeders": ch.get("matched_feeders", []),
                        }
                        for ch in sop_chunks
                    ],
                    "structured_report": parsed.model_dump(),
                    "report": formatted_md,
                    "summary": formatted_md,
                }
            except Exception as exc:
                last_error = exc
                err_upper = str(exc).upper()
                is_transient = any(
                    code in err_upper
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "TIMEOUT")
                )
                if not is_transient:
                    raise HTTPException(status_code=500, detail=f"Gemini report failed: {str(exc)}")
                time.sleep(1.5 * attempt)

    raise HTTPException(
        status_code=503,
        detail=f"All Gemini models failed after retries: {str(last_error)}",
    )


@app.get("/faults/{fault_id}/sop-guidance")
def get_single_fault_sop_guidance(fault_id: int, db: Session = Depends(get_db)):
    """Day 5 single-fault diagnostic guidance combining a live SQLite fault with SOP RAG."""
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Fault ID {fault_id} not found.")
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")

    fault_dict = _serialize_fault(record)
    question = (
        f"What are the mandatory immediate control-room actions, safety/charging rules, "
        f"and P&T relay testing procedures for this live substation fault: "
        f"Feeder='{fault_dict['feeder']}', Zone='{fault_dict['zone']}', "
        f"Relay='{fault_dict['relay']}', Status='{fault_dict['status']}', "
        f"FaultType='{fault_dict['fault_type']}', Current={fault_dict['fault_current_ka']}kA, "
        f"Distance={fault_dict['fault_distance_km']}km, Remarks='{fault_dict['remarks']}'?"
    )

    try:
        guidance = answer_sop_query(question=question, sop_path=SOP_FILE_PATH, top_k=3)
        usage = guidance.get("token_usage") or {}
        telemetry = record_ai_event(
            endpoint="/faults/{id}/sop-guidance",
            latency_ms=guidance.get("latency_ms", 0.0),
            model_used=guidance.get("model_used"),
            prompt_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            total_tokens=usage.get("total_tokens", 0),
            grounded=guidance.get("grounded"),
        )
        guidance["estimated_cost_usd"] = telemetry["estimated_cost_usd"]
        return {"fault": fault_dict, "sop_guidance": guidance}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fault SOP guidance failed: {str(exc)}")


@app.delete("/faults/{fault_id}")
def delete_fault(fault_id: int, db: Session = Depends(get_db)):
    """Delete a specific fault record by ID."""
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Fault ID {fault_id} not found.")
    db.delete(record)
    db.commit()
    return {"message": f"Deleted fault record #{fault_id}."}


# ==============================================================================
# PRODUCTION SOP CHUNKING & HYBRID VECTOR RAG ENDPOINTS (DAYS 3-4 + DAY 7)
# ==============================================================================
@app.get("/sop/chunks")
def get_sop_chunks(
    max_chars: int = Query(default=950, ge=250, le=3000),
    overlap_chars: int = Query(default=160, ge=0, le=500),
    ansi_code: Optional[str] = Query(default=None, description="Filter chunks by ANSI code (e.g., 87T, 21)"),
):
    """Day 3 inspection endpoint exposing section-aware SOP chunks & ANSI metadata."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    chunks = load_and_chunk_document(
        SOP_FILE_PATH,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    if ansi_code:
        code_upper = ansi_code.strip().upper()
        chunks = [c for c in chunks if code_upper in c.ansi_codes]

    return {
        "source_file": os.path.basename(SOP_FILE_PATH),
        "chunk_config": {"max_chars": max_chars, "overlap_chars": overlap_chars},
        "filter_ansi_code": ansi_code,
        "total_chunks": len(chunks),
        "chunks": [c.to_dict() for c in chunks],
    }


@app.get("/sop/index-status")
def sop_index_status():
    """Inspect whether the in-memory Gemini vector index is active and healthy."""
    return get_index_status()


@app.post("/sop/reindex")
def sop_reindex():
    """Force a fresh chunking and Gemini embedding rebuild of substation_sop.md."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    return rebuild_sop_index(SOP_FILE_PATH)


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
