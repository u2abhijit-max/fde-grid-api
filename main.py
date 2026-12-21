import io
import os
import time
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from google import genai
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import FaultRecord, SessionLocal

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


# Automatically populate an empty SQLite DB on Render container startup
def seed_sample_faults_if_empty() -> None:
    db = SessionLocal()
    try:
        if db.query(FaultRecord).count() > 0:
            return

        valid_columns = set(FaultEvent.model_fields.keys())
        csv_path = os.path.join(os.path.dirname(os.path.abspath(_file_)), "sample_faults.csv")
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


# Call Gemini with automatic retry on transient 503/429 errors and model fallback
def _generate_report_with_fallback(api_key: str, prompt: str, retries_per_model: int = 2) -> tuple[str, str]:
    client = genai.Client(api_key=api_key)
    last_error = None

    for model_name in GEMINI_MODEL_FALLBACKS:
        for attempt in range(1, retries_per_model + 1):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                report_text = response.text or "No summary returned by Gemini."
                return report_text, model_name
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


# Generate an AI Shift Handover & Root-Cause Analysis report using Gemini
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
        + "\n\nProvide a concise, structured technical handover covering:\n"
        "1. Executive Shift Summary (total trippings, affected 400kV/220kV feeders, severity)\n"
        "2. Protection & Relay Operation Review (Distance Zone-1/2, Differential 87T, Overcurrent, Auto-Reclose status)\n"
        "3. Probable Root Causes & Recurrent Fault Patterns\n"
        "4. Immediate Action Items & Switchyard Inspection Checklist for Incoming Shift"
    )

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is not configured in Render Environment Variables.",
        )

    try:
        report_text, model_used = _generate_report_with_fallback(api_key=api_key, prompt=prompt)
        return {
            "shift_handover_report": report_text,
            "summary": report_text,
            "report": report_text,
            "model_used": model_used,
            **breakdown,
        }

    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Gemini generation failed after retries: {str(exc)}")


# Delete a single fault record by database ID (kept at bottom after static /faults/* paths)
@app.delete("/faults/{fault_id}")
def delete_fault(fault_id: int, db: Session = Depends(get_db)):
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Fault record not found")
    db.delete(record)
    db.commit()
    return {"message": f"Fault ID {fault_id} deleted"}
