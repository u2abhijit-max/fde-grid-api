import io
import os
import pandas as pd
from fastapi import UploadFile, File
from google import genai
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from database import SessionLocal, FaultRecord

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
#         (@app.delete("/faults/{fault_id}"))
# ==============================================================================

@app.post("/faults/upload-csv")
async def upload_faults_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Ingests a bulk 400kV substation tripping log (.csv) and stores valid fault
    records in the SQLite database.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are supported.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))

        # Normalize CSV column headers to match SQLAlchemy snake_case attributes
        df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

        # Dynamically inspect FaultRecord columns (excluding auto-increment 'id')
        valid_columns = {
            col.name for col in FaultRecord._table_.columns if col.name != "id"
        }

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
@app.post("/faults/summary")
def generate_shift_handover_summary(db: Session = Depends(get_db)):
    """
    Generates a 400kV control-room shift handover and root-cause engineering
    report from stored substation fault events using Gemini.
    """
    records = db.query(FaultRecord).all()
    if not records:
        empty_msg = "No fault events found in the database. Upload a tripping log CSV first."
        return {"summary": empty_msg, "report": empty_msg, "total_events": 0}

    # Serialize stored fault rows into clean context lines for Gemini
    event_lines = []
    for rec in records:
        row_dict = {
            col.name: getattr(rec, col.name)
            for col in FaultRecord._table_.columns
            if col.name != "id"
        }
        event_lines.append(str(row_dict))

    prompt = (
        "You are a Senior 400kV EHV Substation Protection & Control Engineer preparing "
        "an official Shift Handover & Root-Cause Analysis Report for the incoming shift engineer.\n\n"
        "Analyze the following recorded substation tripping and protection events:\n"
        + "\n".join(event_lines)
        + "\n\nProvide a concise, structured technical handover covering:\n"
        "1. Executive Shift Summary (total trippings, affected 400kV feeders/buses, severity)\n"
        "2. Protection & Relay Operation Review (Distance Zone-1/2/3, Differential, Auto-Reclose status)\n"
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
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        report_text = response.text or "No summary returned by Gemini."
        return {
            "summary": report_text,
            "report": report_text,
            "total_events": len(records),
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gemini generation failed: {str(exc)}")

def delete_fault(fault_id: int, db: Session = Depends(get_db)):
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Fault record not found")
    db.delete(record)
    db.commit()
    return {"message": f"Fault ID {fault_id} deleted"}
