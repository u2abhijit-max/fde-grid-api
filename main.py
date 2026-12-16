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

@app.delete("/faults/{fault_id}")
def delete_fault(fault_id: int, db: Session = Depends(get_db)):
    record = db.query(FaultRecord).filter(FaultRecord.id == fault_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Fault record not found")
    db.delete(record)
    db.commit()
    return {"message": f"Fault ID {fault_id} deleted"}
