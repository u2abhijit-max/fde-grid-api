# ⚡ 400kV Substation Fault & AI Shift Handover API (fde-grid-api)

An end-to-end backend and visual control-room dashboard built for EHV substation operations. Ingests protection relay tripping logs, stores them persistently in SQLite, computes live feeder/zone analytics, and generates automated AI Shift Handover & Root-Cause Reports using Google Gemini.

## Key Features
- *REST API (FastAPI)*: Full CRUD endpoints for 400kV/220kV fault events with Pydantic validation.
- *Persistent Storage (SQLite + SQLAlchemy)*: Structured fault_records database with UTC timestamps.
- *Bulk CSV Ingestion*: Upload substation occurrence sheets in one click (POST /faults/upload-csv).
- *Live Analytics*: Automated aggregation by feeder, protection zone, and voltage level (GET /faults/summary).
- *AI Protection Engineer (Google Gemini)*: Generates executive shift handover reports and action items directly from database logs (GET /faults/ai-report).
- *Control-Room UI (Streamlit)*: Interactive dashboard for engineers to upload logs, inspect charts, and trigger AI reports.

## Quick Start
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
fastapi dev main.py