import io
import os
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from google import genai
from pydantic import BaseModel
from sqlalchemy.orm import Session

from database import FaultRecord, SessionLocal

app = FastAPI(title="400kV Substation Fault API (SQLite)")


class FaultEvent(BaseModel):
    feeder_name: str
    voltage_kv: int
    relay_operated: str
    fault_zone: str
    status: str = "Tripped"


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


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


@app.get("/")
def health_check():
    return {"system": "Grid Fault API", "database": "SQLite", "status": "Online"}


@app.get("/faults")
def get_all_faults(zone: Optional[str] = None, db: Session = Depends(get_db)):
    query = db.query(FaultRecord)
    if zone:
        query = query.filter(FaultRecord.fault_zone == zone)
    records = query.all()
    return {"total_events": len(records), "events": records}


@app.post("/faults")
def log_new_fault(event: FaultEvent, db: Session = Depends(get_db)):
    db_record = FaultRecord(**event.model_dump())
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return {"message": "Fault saved to database", "event": db_record}


@app.post("/faults/upload-csv")
async def upload_faults_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """ Ingests a bulk 400kV substation tripping log (.csv) and stores valid fault records in the SQLite database. """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Normalize CSV column headers to match SQLAlchemy snake_case attributes
        df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

        # Match CSV columns against FaultEvent schema fields
        valid_columns = set(FaultEvent.model_fields.keys())

        inserted_count = 0
        for _, row in df.iterrows():
            record_data = {}
            for col_name, value in row.items():
                if col_name in valid_columns and pd.notna(value):
                    # Convert numpy scalar types to native Python types for SQLAlchemy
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


@app.get("/faults/summary")
def get_faults_summary(db: Session = Depends(get_db)):
    """ Returns aggregated tripping counts by feeder, protection zone, relay type, a…
