from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="400kV Substation Fault API")

class FaultEvent(BaseModel):
    feeder_name: str
    voltage_kv: int
    relay_operated: str
    fault_zone: str
    status: str = "Tripped"

# Temporary in-memory log (we will connect SQL in Week 2)
fault_logs = [
    {
        "feeder_name": "400kV Dhule-Bableshwar Line 1",
        "voltage_kv": 400,
        "relay_operated": "Distance Protection (21)",
        "fault_zone": "Zone 1",
        "status": "Auto-Reclosed"
    }
]

@app.get("/")
def health_check():
    return {"system": "Grid Fault API", "status": "Online"}

@app.get("/faults")
def get_all_faults():
    return {"total_events": len(fault_logs), "events": fault_logs}

@app.post("/faults")
def log_new_fault(event: FaultEvent):
    fault_logs.append(event.model_dump())
    return {"message": "Fault logged successfully", "event": event}