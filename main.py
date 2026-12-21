"""
400kV/220kV EHV Substation Fault Analytics, AI Shift Handover & Production RAG API

Combines:
- Day 1: FastAPI + SQLAlchemy SQLite backend, CSV ingestion, zero-downtime auto-seeding
- Day 2: Deterministic fault aggregations + schema-validated Gemini Shift Handover reports
         with automatic retry & model fallback (gemini-2.5-flash -> gemini-2.5-flash-lite)
- Day 3: Section-aware Substation SOP document chunking & ANSI-code inspection (/sop/chunks)
- Day 4: Hybrid Vector Search (Gemini embeddings + cosine similarity + ANSI boosting)
         and strictly grounded SOP Q&A with [SOP-X.Y] citations (/sop/query)
- Day 5: Live Fault Telemetry + SOP RAG cross-referencing (/faults/ai-report &
         /faults/{fault_id}/sop-guidance)
- Day 6: Multi-Tool Gemini AI Copilot with live SQLite & SOP RAG tool calling (/agent/chat)
"""

import io
import os
import tempfile
import time
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Literal, Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from sqlalchemy import Column, Float, Integer, String, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from rag_chunker import chunk_sop_text, load_and_chunk_document
from rag_engine import (
    answer_sop_query,
    get_index_status,
    rebuild_sop_index,
    retrieve_sop_context_for_faults,
)
from agent_engine import run_grid_copilot

# ==============================================================================
# CONFIGURATION & DATABASE SETUP
# ==============================================================================
BASE_DIR = os.getcwd()
DATABASE_URL = f"sqlite:///{os.path.join(BASE_DIR, 'grid_faults.db')}"
SOP_FILE_PATH = os.path.join(BASE_DIR, "substation_sop.md")
SAMPLE_CSV_PATH = os.path.join(BASE_DIR, "sample_faults.csv")

REPORT_MODEL_FALLBACKS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class FaultRecord(Base):
    """SQLAlchemy ORM model representing a single 400kV/220kV substation fault event."""

    __tablename__ = "fault_records"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(String, nullable=True)
    feeder = Column(String, index=True, nullable=False)
    zone = Column(String, index=True, nullable=False)
    relay = Column(String, nullable=False)
    status = Column(String, nullable=False)
    fault_type = Column(String, nullable=True)
    fault_current_ka = Column(Float, nullable=True)
    fault_distance_km = Column(Float, nullable=True)
    remarks = Column(String, nullable=True)


# Create database tables on module load
Base.metadata.create_all(bind=engine)


# ==============================================================================
# PYDANTIC SCHEMAS (REQUESTS & STRUCTURED AI RESPONSES)
# ==============================================================================
class FaultEvent(BaseModel):
    """Input validation schema for logging a substation tripping/fault record."""

    timestamp: Optional[str] = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    )
    feeder: str = Field(..., min_length=2, description="Feeder, ICT, or Busbar name")
    zone: str = Field(..., min_length=2, description="Protection zone or element (e.g., Zone 1, 87T)")
    relay: str = Field(..., min_length=2, description="Operated relay type/ANSI code")
    status: str = Field(..., min_length=2, description="Post-fault breaker/reclose status")
    fault_type: Optional[str] = Field(default="L-G", description="Fault phase classification")
    fault_current_ka: Optional[float] = Field(default=None, description="Measured fault current in kA")
    fault_distance_km: Optional[float] = Field(default=None, description="Relay fault locator distance in km")
    remarks: Optional[str] = Field(default=None, description="Control-room shift notes")


class ShiftHandoverReport(BaseModel):
    """Schema-enforced structured Gemini output for SOP-grounded control-room shift handovers."""

    shift_severity: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    executive_summary: str
    safety_alerts: list[str]
    critical_feeders: list[str]
    relay_operation_review: list[str]
    probable_root_causes: list[str]
    action_checklist: list[str]
    sop_citations: list[str]


class SOPQueryRequest(BaseModel):
    """Request body schema for POST /sop/query grounded RAG endpoint."""

    question: str = Field(..., min_length=3, description="Protection or switching SOP question")
    top_k: int = Field(default=3, ge=1, le=8, description="Number of SOP chunks to retrieve")
    ansi_code: Optional[str] = Field(
        default=None,
        description="Optional ANSI protection code filter (e.g., 87T, 21, 50BF, 79)",
    )


class AgentChatRequest(BaseModel):
    """Request body schema for POST /agent/chat multi-tool AI Copilot."""

    message: str = Field(..., min_length=2, description="Control-room engineer question or request")
    history: Optional[list[dict[str, str]]] = Field(
        default=None,
        description="Optional recent chat history: [{'role': 'user'|'assistant', 'content': '...'}]",
    )


# ==============================================================================
# STARTUP AUTO-SEEDING & LIFESPAN
# ==============================================================================
DEFAULT_SEED_FAULTS = [
    {
        "timestamp": "2026-12-20 06:14:22",
        "feeder": "400kV Dhule-Bableshwar Line 1",
        "zone": "Zone 1",
        "relay": "Distance (21) + Auto-Reclose (79)",
        "status": "Auto-Reclose Success",
        "fault_type": "R-N Transient",
        "fault_current_ka": 9.4,
        "fault_distance_km": 42.6,
        "remarks": "Single-phase AR successful after 1.0s dead time; SLDC informed.",
    },
    {
        "timestamp": "2026-12-20 11:38:05",
        "feeder": "400kV Dhule-Bableshwar Line 1",
        "zone": "Zone 2",
        "relay": "Distance (21)",
        "status": "Locked Out",
        "fault_type": "Y-B-N",
        "fault_current_ka": 14.8,
        "fault_distance_km": 118.2,
        "remarks": "Second trip within 24h; carrier receive check requested with remote end.",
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
        "fault_type": "B-N High Resistance",
        "fault_current_ka": 4.1,
        "fault_distance_km": 28.5,
        "remarks": "High-resistance earth fault; daytime corridor patrolling scheduled.",
    },
]


def _normalize_row_to_fault_dict(row: dict) -> dict:
    """Map flexible CSV column headers onto FaultRecord attributes cleanly."""
    clean = {
        str(k).strip().lower().replace(" ", "_"): v
        for k, v in row.items()
        if pd.notna(v)
    }

    def pick(keys: tuple[str, ...], default=None):
        for key in keys:
            if key in clean and str(clean[key]).strip() != "":
                val = clean[key]
                return val.item() if hasattr(val, "item") else val
        return default

    feeder = pick(("feeder", "feeder_name", "line", "bay", "equipment"))
    if not feeder:
        return {}

    def to_float(val):
        if val is None:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    return {
        "timestamp": str(
            pick(
                ("timestamp", "date", "event_time", "time"),
                datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            )
        ),
        "feeder": str(feeder),
        "zone": str(pick(("zone", "protection_zone", "fault_zone"), "Zone 1")),
        "relay": str(pick(("relay", "relay_operated", "protection", "ansi_relay"), "Distance (21)")),
        "status": str(pick(("status", "breaker_status", "ar_status", "result"), "Tripped")),
        "fault_type": str(pick(("fault_type", "phase", "type"), "L-G")),
        "fault_current_ka": to_float(pick(("fault_current_ka", "current_ka", "fault_current"))),
        "fault_distance_km": to_float(pick(("fault_distance_km", "distance_km", "distance"))),
        "remarks": str(pick(("remarks", "notes", "description"), "")) or None,
    }


def _seed_database_if_empty() -> None:
    """Ensure the SQLite database always contains sample 400kV/220kV data after container restarts."""
    db = SessionLocal()
    try:
        if db.query(FaultRecord).count() > 0:
            return

        seeded_rows: list[dict] = []
        if os.path.exists(SAMPLE_CSV_PATH):
            try:
                df = pd.read_csv(SAMPLE_CSV_PATH)
                for _, row in df.iterrows():
                    mapped = _normalize_row_to_fault_dict(row.to_dict())
                    if mapped:
                        seeded_rows.append(mapped)
            except Exception as exc:
                print(f"[startup] Could not read sample_faults.csv ({exc}); using built-in seed data.")

        if not seeded_rows:
            seeded_rows = DEFAULT_SEED_FAULTS

        for item in seeded_rows:
            db.add(FaultRecord(**item))
        db.commit()
        print(f"[startup] Auto-seeded {len(seeded_rows)} substation fault records.")
    except Exception as exc:
        db.rollback()
        print(f"[startup] Auto-seed error: {exc}")
    finally:
        db.close()


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup hook: auto-seed SQLite DB and warm the Day 4/5 SOP vector index if available."""
    _seed_database_if_empty()
    if os.path.exists(SOP_FILE_PATH):
        try:
            status = rebuild_sop_index(SOP_FILE_PATH)
            print(f"[startup] SOP index ready: {status}")
        except Exception as exc:
            print(f"[startup] SOP index warmup deferred: {exc}")
    yield


# ==============================================================================
# FASTAPI APPLICATION INSTANCE
# ==============================================================================
app = FastAPI(
    title="400kV EHV Substation Fault Analytics & RAG API",
    description="Production FDE API for substation fault telemetry, structured AI handovers, SOP RAG, and multi-tool Copilot.",
    version="6.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    """FastAPI dependency yielding a scoped SQLAlchemy database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _serialize_fault(rec: FaultRecord) -> dict:
    """Convert a FaultRecord ORM row into a JSON-ready dictionary."""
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


def _format_handover_markdown(report: ShiftHandoverReport) -> str:
    """Render a validated SOP-grounded ShiftHandoverReport object into readable Markdown."""
    sections = [
        f"### Shift Severity: {report.shift_severity}",
        f"#### Executive Summary\n{report.executive_summary}",
    ]
    if report.safety_alerts:
        sections.append(
            "#### Critical Safety & Charging Alerts\n"
            + "\n".join(f"- ALERT: {item}" for item in report.safety_alerts)
        )
    sections.extend(
        [
            "#### Critical Feeders & Equipment\n"
            + "\n".join(f"- {item}" for item in report.critical_feeders),
            "#### Relay Operation Review (SOP Cross-Referenced)\n"
            + "\n".join(f"- {item}" for item in report.relay_operation_review),
            "#### Probable Root Causes\n"
            + "\n".join(f"- {item}" for item in report.probable_root_causes),
            "#### Action & P&T Testing Checklist for Incoming Shift\n"
            + "\n".join(f"- [ ] {item}" for item in report.action_checklist),
        ]
    )
    if report.sop_citations:
        sections.append(
            "#### SOP Sections Referenced\n"
            + ", ".join(f"[{sec}]" for sec in report.sop_citations)
        )
    return "\n\n".join(sections)


# ==============================================================================
# HEALTH & FAULT TELEMETRY ENDPOINTS (DAYS 1-2)
# ==============================================================================
@app.get("/")
def health_check(db: Session = Depends(get_db)):
    """Service health and operational status summary."""
    return {
        "status": "online",
        "version": "6.0.0",
        "service": "400kV EHV Substation Fault Analytics & RAG API",
        "fault_records_count": db.query(FaultRecord).count(),
        "sop_index": get_index_status(),
    }


@app.get("/faults")
def list_faults(
    zone: Optional[str] = Query(default=None, description="Optional case-insensitive zone filter"),
    db: Session = Depends(get_db),
):
    """Retrieve stored substation fault records, optionally filtered by protection zone."""
    query = db.query(FaultRecord)
    if zone:
        query = query.filter(FaultRecord.zone.ilike(f"%{zone.strip()}%"))
    records = query.order_by(FaultRecord.id.desc()).all()
    return [_serialize_fault(rec) for rec in records]


@app.post("/faults")
def create_fault(event: FaultEvent, db: Session = Depends(get_db)):
    """Log a single validated substation fault event."""
    record = FaultRecord(**event.model_dump())
    db.add(record)
    db.commit()
    db.refresh(record)
    return {"message": "Fault event logged successfully.", "fault": _serialize_fault(record)}


@app.post("/faults/upload-csv")
async def upload_faults_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Bulk ingest a 400kV/220kV tripping log (.csv) into SQLite."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        inserted_count = 0

        for _, row in df.iterrows():
            mapped = _normalize_row_to_fault_dict(row.to_dict())
            if mapped:
                db.add(FaultRecord(**mapped))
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
    """Compute deterministic fault counts by feeder, zone, relay, and status."""
    records = db.query(FaultRecord).all()
    return {
        "total_faults": len(records),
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
    Day 5 Telemetry + RAG Shift Handover:
    Cross-references live SQLite substation fault events against retrieved SOP
    procedures (substation_sop.md) and generates a schema-validated,
    citation-grounded Shift Handover Report with retry & model fallback.
    """
    started_at = time.perf_counter()
    records = db.query(FaultRecord).all()
    if not records:
        empty_msg = "No fault events found in the database. Upload a tripping log CSV first."
        return {"summary": empty_msg, "report": empty_msg, "total_events": 0}

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in Render Environment Variables.",
        )

    serialized_events = [_serialize_fault(rec) for rec in records]

    # Retrieve relevant SOP excerpts for all active shift fault patterns (graceful fallback)
    sop_chunks: list[dict] = []
    retrieval_mode = "unavailable"
    if os.path.exists(SOP_FILE_PATH):
        try:
            sop_chunks, retrieval_mode = retrieve_sop_context_for_faults(
                fault_events=serialized_events,
                sop_path=SOP_FILE_PATH,
                top_k_per_fault=2,
                max_total_chunks=6,
                api_key=api_key,
            )
        except Exception as exc:
            print(f"[ai-report] SOP retrieval degraded gracefully: {exc}")

    if sop_chunks:
        sop_context_blocks = [
            f"--- SOP [{ch['section_id']} | {ch['chunk_id']}] "
            f"(Matched: {', '.join(ch.get('matched_feeders', []))}) ---\n{ch['content']}"
            for ch in sop_chunks
        ]
        sop_section_text = "\n\n".join(sop_context_blocks)
    else:
        sop_section_text = "No bundled SOP manual excerpts were available for this request."

    prompt = (
        "You are a Senior 400kV EHV Substation Protection & Control Engineer preparing "
        "an official, SOP-grounded Shift Handover & Root-Cause Analysis Report.\n\n"
        "LIVE SUBSTATION FAULT EVENTS:\n"
        + "\n".join(str(ev) for ev in serialized_events)
        + "\n\nRETRIEVED SUBSTATION SOP PROCEDURES:\n"
        + sop_section_text
        + "\n\nMANDATORY ENGINEERING & GROUNDING RULES:\n"
        "1. Classify shift_severity strictly according to [SOP-5.2] (CRITICAL if any 87T/87B, "
        "50BF/LBB, or major equipment lockout occurred; HIGH for Zone-2/Zone-3 or repeated trips).\n"
        "2. Populate safety_alerts with every critical NO-CHARGING rule, bus-isolation rule, "
        "PTW/LOTO check, or SLDC clearance requirement triggered by the active faults, citing [SOP-X.Y].\n"
        "3. In relay_operation_review and action_checklist, cross-reference each tripped feeder/ICT "
        "against the retrieved SOPs (e.g., DGA, IR/PI, TTR, SFRA for 87T [SOP-3.1]; carrier/PLCC and "
        "remote-end check for Zone-2 [SOP-2.2]; DR download and patrolling for Zone-1/AR [SOP-2.1]).\n"
        "4. Include inline bracket citations like [SOP-3.1] and list all unique SOP section IDs "
        "you actually used inside sop_citations (e.g., ['SOP-2.1', 'SOP-2.2', 'SOP-3.1', 'SOP-5.2']).\n"
        "5. Never invent measurements, relay pickup settings, or SOP section IDs not present above."
    )

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ShiftHandoverReport,
        temperature=0.15,
    )

    last_error = None
    for model_name in REPORT_MODEL_FALLBACKS:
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
                return {
                    "model_used": model_name,
                    "rag_enabled": len(sop_chunks) > 0,
                    "retrieval_mode": retrieval_mode,
                    "latency_ms": elapsed_ms,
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
                    raise HTTPException(status_code=500, detail=f"Gemini report failed: {exc}")
                time.sleep(1.5 * attempt)

    raise HTTPException(status_code=503, detail=f"All Gemini models unavailable: {last_error}")


@app.get("/faults/{fault_id}/sop-guidance")
def get_fault_sop_guidance(
    fault_id: int,
    top_k: int = Query(default=3, ge=1, le=6),
    db: Session = Depends(get_db),
):
    """
    Day 5 Single-Fault Diagnostic Endpoint:
    Reads a live fault record from SQLite and retrieves exact, cited SOP response
    and relay-testing steps for that specific event.
    """
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Fault ID {fault_id} not found.")
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")

    fault_data = _serialize_fault(record)
    diagnostic_question = (
        f"What are the mandatory immediate control-room actions, safety/charging rules, "
        f"and P&T relay testing procedures for this live substation fault: "
        f"Feeder='{fault_data['feeder']}', Zone='{fault_data['zone']}', "
        f"Relay='{fault_data['relay']}', Status='{fault_data['status']}', "
        f"FaultType='{fault_data['fault_type']}', DistanceKm={fault_data['fault_distance_km']}, "
        f"Remarks='{fault_data['remarks'] or ''}'?"
    )

    try:
        guidance = answer_sop_query(
            question=diagnostic_question,
            sop_path=SOP_FILE_PATH,
            top_k=top_k,
        )
        return {
            "fault": fault_data,
            "sop_guidance": guidance,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Fault SOP guidance failed: {str(exc)}")


@app.delete("/faults/{fault_id}")
def delete_fault(fault_id: int, db: Session = Depends(get_db)):
    """Delete a specific fault record by its integer ID."""
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Fault ID {fault_id} not found.")
    db.delete(record)
    db.commit()
    return {"message": f"Fault ID {fault_id} deleted successfully."}


# ==============================================================================
# SOP DOCUMENT CHUNKING ENDPOINTS (DAY 3)
# ==============================================================================
@app.get("/sop/chunks")
def get_sop_chunks(
    ansi_code: Optional[str] = Query(
        default=None,
        description="Optional ANSI protection code filter (e.g., 87T, 21, 50/51, 50BF, 79)",
    ),
    max_chars: int = Query(default=950, ge=250, le=3000),
    overlap_chars: int = Query(default=160, ge=0, le=600),
):
    """Inspect section-aware chunks and extracted metadata from the bundled SOP manual."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(
            status_code=404,
            detail=f"Bundled SOP file not found at {SOP_FILE_PATH}. Commit substation_sop.md to the repo.",
        )

    try:
        chunks = load_and_chunk_document(
            file_path=SOP_FILE_PATH,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        if ansi_code:
            target = ansi_code.strip().upper()
            chunks = [c for c in chunks if target in c.ansi_codes]

        return {
            "source_file": os.path.basename(SOP_FILE_PATH),
            "chunk_config": {"max_chars": max_chars, "overlap_chars": overlap_chars},
            "filter_ansi_code": ansi_code.upper() if ansi_code else None,
            "total_chunks": len(chunks),
            "chunks": [c.to_dict() for c in chunks],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP chunking failed: {str(exc)}")


@app.post("/sop/upload-chunk")
async def upload_and_chunk_sop(
    file: UploadFile = File(...),
    max_chars: int = Query(default=950, ge=250, le=3000),
    overlap_chars: int = Query(default=160, ge=0, le=600),
):
    """Upload a .md, .txt, or .pdf protection manual and preview section-aware chunks."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".md", ".markdown", ".txt", ".pdf"):
        raise HTTPException(status_code=400, detail="Supported formats: .md, .txt, .pdf")

    try:
        raw_bytes = await file.read()
        if ext == ".pdf":
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(raw_bytes)
                    tmp_path = tmp_file.name
                chunks = load_and_chunk_document(
                    file_path=tmp_path,
                    max_chars=max_chars,
                    overlap_chars=overlap_chars,
                    source_label=file.filename,
                )
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.remove(tmp_path)
        else:
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            chunks = chunk_sop_text(
                raw_text=raw_text,
                source_file=file.filename,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )

        return {
            "source_file": file.filename,
            "total_chunks": len(chunks),
            "chunks": [c.to_dict() for c in chunks],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document chunking error: {str(exc)}")


# ==============================================================================
# VECTOR SEARCH & GROUNDED RAG ENDPOINTS (DAY 4)
# ==============================================================================
@app.get("/sop/index-status")
def sop_index_status():
    """Return telemetry for the in-memory SOP vector index (model, chunk count, mode)."""
    return get_index_status()


@app.post("/sop/reindex")
def sop_reindex():
    """Force-rebuild the in-memory SOP vector index from substation_sop.md."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    try:
        return rebuild_sop_index(SOP_FILE_PATH)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP reindex failed: {str(exc)}")


@app.get("/sop/query")
def query_sop_get(
    question: str = Query(..., min_length=3, description="Protection or switching SOP question"),
    top_k: int = Query(default=3, ge=1, le=8),
    ansi_code: Optional[str] = Query(
        default=None,
        description="Optional ANSI protection code filter (e.g., 87T, 21, 50BF, 79)",
    ),
):
    """Answer an EHV substation SOP question with strict [SOP-X.Y] citations (GET for easy browser testing)."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    try:
        return answer_sop_query(
            question=question,
            sop_path=SOP_FILE_PATH,
            top_k=top_k,
            ansi_code=ansi_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP RAG query failed: {str(exc)}")


@app.post("/sop/query")
def query_sop_post(payload: SOPQueryRequest):
    """Answer an EHV substation SOP question with strict [SOP-X.Y] citations (POST JSON)."""
    if not os.path.exists(SOP_FILE_PATH):
        raise HTTPException(status_code=404, detail="substation_sop.md not found in repo.")
    try:
        return answer_sop_query(
            question=payload.question,
            sop_path=SOP_FILE_PATH,
            top_k=payload.top_k,
            ansi_code=payload.ansi_code,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP RAG query failed: {str(exc)}")


# ==============================================================================
# MULTI-TOOL AI AGENT / COPILOT ENDPOINTS (DAY 6)
# ==============================================================================
@app.get("/agent/chat")
def agent_chat_get(
    message: str = Query(..., min_length=2, description="Engineer question for the Multi-Tool Copilot"),
    db: Session = Depends(get_db),
):
    """
    Day 6 Multi-Tool Copilot (GET for quick browser verification):
    Dynamically invokes SQLite fault queries and SOP vector search via Gemini tool calling.
    """
    try:
        return run_grid_copilot(
            message=message,
            db=db,
            fault_model=FaultRecord,
            sop_path=SOP_FILE_PATH,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(exc)}")


@app.post("/agent/chat")
def agent_chat_post(payload: AgentChatRequest, db: Session = Depends(get_db)):
    """
    Day 6 Multi-Tool Copilot (POST JSON with optional conversation history):
    Used by the Streamlit Control-Room Copilot tab.
    """
    try:
        return run_grid_copilot(
            message=payload.message,
            db=db,
            fault_model=FaultRecord,
            sop_path=SOP_FILE_PATH,
            history=payload.history,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(exc)}")
