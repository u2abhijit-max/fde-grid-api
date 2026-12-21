""" 400kV/220kV EHV Substation Fault Analytics & AI Shift Handover API Includes: - Phase 1 (Days 1-2): SQLite CRUD, CSV ingestion, startup auto-seeding, Pydantic-enforced Structured JSON Gemini reports with retry & model fallback. - Phase 2 (Day 3): Section-aware SOP document chunking inspection endpoints (/sop/chunks and /sop/ingest-preview). """

import io
import os
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from google import genai
from google.genai import types
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import FaultRecord, SessionLocal
from rag_chunker import load_and_chunk_document

# Resolve the absolute directory containing main.py once at startup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Default Dhule 400kV/220kV substation fault records used if sample_faults.csv is missing
DEFAULT_SAMPLE_FAULTS = [
    {
        "feeder_name": "400kV Dhule-Bableshwar Line 1",
        "voltage_kv": 400,
        "relay_operated": "Distance Protection (21)",
        "fault_zone": "Zone 1",
        "status": "Auto-Reclosed",
    },
    {
        "feeder_name": "400kV Dhule-Bableshwar Line 1",
        "voltage_kv": 400,
        "relay_operated": "Distance Protection (21)",
        "fault_zone": "Zone 2",
        "status": "Tripped",
    },
    {
        "feeder_name": "400kV Dhule-Khandwa Line 2",
        "voltage_kv": 400,
        "relay_operated": "Overcurrent (50/51)",
        "fault_zone": "Zone 1",
        "status": "Tripped",
    },
    {
        "feeder_name": "220kV Dhule-Nandurbar Line",
        "voltage_kv": 220,
        "relay_operated": "Distance Protection (21)",
        "fault_zone": "Zone 1",
        "status": "Auto-Reclosed",
    },
    {
        "feeder_name": "400kV ICT-1 Transformer",
        "voltage_kv": 400,
        "relay_operated": "Differential (87T)",
        "fault_zone": "Local",
        "status": "Tripped",
    },
]

# Ordered Gemini models: primary model first, lightweight fallback second
GEMINI_MODEL_FALLBACKS = ("gemini-2.5-flash", "gemini-2.5-flash-lite")


# Pydantic schema for validating incoming substation fault records
class FaultEvent(BaseModel):
    feeder_name: str
    voltage_kv: int
    relay_operated: str
    fault_zone: str
    status: str = "Tripped"


# Pydantic schema enforcing Structured JSON Output from Gemini
class ShiftHandoverReport(BaseModel):
    shift_severity: str
    executive_summary: str
    critical_feeders: list[str]
    relay_operation_review: list[str]
    probable_root_causes: list[str]
    action_checklist: list[str]


# Automatically populate an empty SQLite DB on Render container startup
def seed_sample_faults_if_empty() -> None:
    db = SessionLocal()
    try:
        if db.query(FaultRecord).count() > 0:
            return

        valid_columns = set(FaultEvent.model_fields.keys())
        csv_path = os.path.join(BASE_DIR, "sample_faults.csv")
        inserted = 0

        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

            for _, row in df.iterrows():
                record_data = {}
                for col_name, value in row.items():
                    if col_name in valid_columns and pd.notna(value):
                        record_data[col_name] = value.item() if hasattr(value, "item") else value

                if record_data:
                    db.add(FaultRecord(**record_data))
                    inserted += 1

        if inserted == 0:
            for sample in DEFAULT_SAMPLE_FAULTS:
                db.add(FaultRecord(**sample))
                inserted += 1

        db.commit()
        print(f"[startup-seed] Inserted {inserted} sample fault records into SQLite.")

    except Exception as exc:
        db.rollback()
        print(f"[startup-seed] Skipped auto-seed due to error: {exc}")
    finally:
        db.close()


# FastAPI lifespan hook runs once when the server boots
@asynccontextmanager
async def lifespan(app: FastAPI):
    seed_sample_faults_if_empty()
    yield


# Initialize FastAPI application
app = FastAPI(title="400kV Substation Fault API (SQLite)", lifespan=lifespan)


# Database session dependency for per-request SQLite connections
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# Helper function to aggregate tripping counts for dashboard charts
def _build_fault_breakdown(records: list) -> dict:
    by_feeder = {}
    by_zone = {}
    by_relay = {}
    by_status = {}

    for rec in records:
        feeder = getattr(rec, "feeder_name", None) or "Unknown Feeder"
        zone = getattr(rec, "fault_zone", None) or "Unknown Zone"
        relay = getattr(rec, "relay_operated", None) or "Unknown Relay"
        status = getattr(rec, "status", None) or "Unknown Status"

        by_feeder[feeder] = by_feeder.get(feeder, 0) + 1
        by_zone[zone] = by_zone.get(zone, 0) + 1
        by_relay[relay] = by_relay.get(relay, 0) + 1
        by_status[status] = by_status.get(status, 0) + 1

    return {
        "total_events": len(records),
        "by_feeder": by_feeder,
        "by_zone": by_zone,
        "by_relay": by_relay,
        "by_status": by_status,
    }


# Format validated ShiftHandoverReport JSON into clean Markdown for Streamlit
def _format_report_markdown(report: ShiftHandoverReport, model_used: str) -> str:
    feeders_md = "\n".join(f"- {item}" for item in report.critical_feeders) or "- None"
    relays_md = "\n".join(f"- {item}" for item in report.relay_operation_review) or "- None"
    causes_md = "\n".join(f"- {item}" for item in report.probable_root_causes) or "- None"
    actions_md = "\n".join(f"- [ ] {item}" for item in report.action_checklist) or "- [ ] No immediate actions"

    return (
        f"### Shift Severity: {report.shift_severity.upper()}\n\n"
        f"#### 1. Executive Shift Summary\n"
        f"{report.executive_summary}\n\n"
        f"#### 2. Critical Feeders & Equipment Requiring Attention\n"
        f"{feeders_md}\n\n"
        f"#### 3. Protection & Relay Operation Review\n"
        f"{relays_md}\n\n"
        f"#### 4. Probable Root Causes & Fault Patterns\n"
        f"{causes_md}\n\n"
        f"#### 5. Incoming Shift Inspection Checklist\n"
        f"{actions_md}\n\n"
        f"---\n"
        f"Generated with structured Pydantic schema via {model_used}."
    )


# Call Gemini with Structured JSON Output, retry on 503/429, and model fallback
def _generate_structured_report_with_fallback( api_key: str, prompt: str, retries_per_model: int = 2, ) -> tuple[ShiftHandoverReport, str]:
    client = genai.Client(api_key=api_key)
    last_error = None

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ShiftHandoverReport,
        temperature=0.2,
    )

    for model_name in GEMINI_MODEL_FALLBACKS:
        for attempt in range(1, retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                if not response.text:
                    raise RuntimeError("Empty JSON response returned by Gemini.")
                structured_report = ShiftHandoverReport.model_validate_json(response.text)
                return structured_report, model_name
            except Exception as exc:
                last_error = exc
                err_msg = str(exc).upper()
                is_transient = any(
                    code in err_msg
                    for code in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "OVERLOADED", "TIMEOUT")
                )
                if not is_transient:
                    raise

                wait_seconds = 1.5 * attempt
                print(
                    f"[gemini-retry] {model_name} attempt {attempt}/{retries_per_model} "
                    f"hit transient error; retrying in {wait_seconds}s..."
                )
                time.sleep(wait_seconds)

    raise RuntimeError(f"All Gemini models failed after retries: {last_error}")


# Health check endpoint
@app.get("/")
def health_check():
    return {"system": "Grid Fault API", "database": "SQLite", "status": "Online"}


# Retrieve all logged fault events, optionally filtered by protection zone
@app.get("/faults")
def get_all_faults(zone: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(FaultRecord)
    if zone:
        query = query.filter(FaultRecord.fault_zone == zone)
    records = query.all()
    return {"total_events": len(records), "events": records}


# Log a single fault event into the SQLite database
@app.post("/faults")
def log_new_fault(event: FaultEvent, db: Session = Depends(get_db)):
    db_record = FaultRecord(**event.model_dump())
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return {"message": "Fault saved to database", "event": db_record}


# Bulk ingest 400kV substation tripping logs from an uploaded CSV file
@app.post("/faults/upload-csv")
async def upload_faults_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Normalize CSV column headers to match snake_case schema attributes
        df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

        # Match CSV columns against FaultEvent schema fields
        valid_columns = set(FaultEvent.model_fields.keys())

        inserted_count = 0
        for _, row in df.iterrows():
            record_data = {}
            for col_name, value in row.items():
                if col_name in valid_columns and pd.notna(value):
                    record_data[col_name] = value.item() if hasattr(value, "item") else value

            if record_data:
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


# Return aggregated tripping metrics for Streamlit analytics bar charts
@app.get("/faults/summary")
def get_faults_summary(db: Session = Depends(get_db)):
    records = db.query(FaultRecord).all()
    return _build_fault_breakdown(records)


# Generate a Structured AI Shift Handover & Root-Cause Analysis report using Gemini
@app.get("/faults/ai-report")
@app.post("/faults/ai-report")
@app.get("/faults/report")
@app.post("/faults/report")
@app.post("/faults/summary")
def generate_shift_handover_report(db: Session = Depends(get_db)):
    records = db.query(FaultRecord).all()
    breakdown = _build_fault_breakdown(records)

    if not records:
        empty_msg = "No fault events found in the database. Upload a tripping log CSV first."
        return {
            "shift_handover_report": empty_msg,
            "structured_report": None,
            "summary": empty_msg,
            "report": empty_msg,
            "model_used": None,
            **breakdown,
        }

    field_names = list(FaultEvent.model_fields.keys())
    event_lines = []
    for rec in records:
        row_dict = {name: getattr(rec, name, None) for name in field_names}
        event_lines.append(str(row_dict))

    prompt = (
        "You are a Senior 400kV EHV Substation Protection & Control Engineer preparing "
        "an official Shift Handover & Root-Cause Analysis Report for the incoming shift engineer.\n\n"
        "Analyze the following recorded substation tripping and protection events:\n"
        + "\n".join(event_lines)
        + "\n\nFill every field of the JSON schema accurately:\n"
        "- shift_severity: One of CRITICAL, HIGH, MODERATE, or LOW (rate CRITICAL if 87T Differential or repeated feeder lockouts occurred).\n"
        "- executive_summary: Concise 2-3 sentence summary of total trippings, affected 400kV/220kV feeders, and grid impact.\n"
        "- critical_feeders: List of highest-priority feeders or transformers needing immediate attention.\n"
        "- relay_operation_review: Bullet points reviewing Distance (21) Zone-1/2, Differential (87T), Overcurrent (50/51), and Auto-Reclose status.\n"
        "- probable_root_causes: Specific technical root causes and recurrent fault patterns.\n"
        "- action_checklist: Concrete switchyard inspection and relay-testing steps for the incoming shift."
    )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in Render Environment Variables.",
        )

    try:
        structured_report, model_used = _generate_structured_report_with_fallback(
            api_key=api_key,
            prompt=prompt,
        )
        markdown_text = _format_report_markdown(structured_report, model_used)
        return {
            "shift_handover_report": markdown_text,
            "structured_report": structured_report.model_dump(),
            "summary": markdown_text,
            "report": markdown_text,
            "model_used": model_used,
            **breakdown,
        }

    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Gemini generation failed after retries: {str(exc)}")


# Inspect section-aware chunks generated from the bundled 400kV SOP manual (Day 3 RAG)
@app.get("/sop/chunks")
def get_sop_chunks( ansi_code: Optional[str] = None, max_chars: int = 950, overlap_chars: int = 160, ):
    try:
        sop_path = os.path.join(BASE_DIR, "substation_sop.md")
        if not os.path.exists(sop_path):
            raise HTTPException(
                status_code=404,
                detail=f"substation_sop.md not found at {sop_path}.",
            )

        safe_max_chars = max(250, min(max_chars, 3000))
        safe_overlap = max(0, min(overlap_chars, safe_max_chars // 2))
        chunks = load_and_chunk_document(
            sop_path,
            max_chars=safe_max_chars,
            overlap_chars=safe_overlap,
        )

        if ansi_code:
            target = ansi_code.strip().upper()
            chunks = [c for c in chunks if target in c.ansi_codes]

        return {
            "source_file": "substation_sop.md",
            "chunk_config": {"max_chars": safe_max_chars, "overlap_chars": safe_overlap},
            "filter_ansi_code": ansi_code,
            "total_chunks": len(chunks),
            "chunks": [chunk.to_dict() for chunk in chunks],
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SOP chunking failed: {str(exc)}")


# Preview chunking on any uploaded .md, .txt, or .pdf relay manual without overwriting storage
@app.post("/sop/ingest-preview")
async def preview_uploaded_sop_chunks( file: UploadFile = File(...), max_chars: int = 950, overlap_chars: int = 160, ):
    filename = file.filename or "uploaded_sop.txt"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".md", ".markdown", ".txt", ".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload a .md, .txt, or .pdf manual.",
        )

    tmp_path = None
    try:
        safe_max_chars = max(250, min(max_chars, 3000))
        safe_overlap = max(0, min(overlap_chars, safe_max_chars // 2))

        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp_file:
            tmp_file.write(contents)
            tmp_path = tmp_file.name

        chunks = load_and_chunk_document(
            tmp_path,
            max_chars=safe_max_chars,
            overlap_chars=safe_overlap,
            source_label=filename,
        )
        return {
            "source_file": filename,
            "chunk_config": {"max_chars": safe_max_chars, "overlap_chars": safe_overlap},
            "total_chunks": len(chunks),
            "chunks": [chunk.to_dict() for chunk in chunks],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document ingestion error: {str(exc)}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


# Delete a single fault record by database ID (kept at bottom after static /faults/* paths)
@app.delete("/faults/{fault_id}")
def delete_fault(fault_id: int, db: Session = Depends(get_db)):
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Fault record not found")
    db.delete(record)
    db.commit()
    return {"message": f"Fault ID {fault_id} deleted"}
