400kV EHV Substation Fault Analytics & AI Shift Handover Platform

An end-to-end Forward Deployed Engineering (FDE) application built for 400kV/220kV Extra-High Voltage (EHV) substation control rooms. It ingests tripping logs via CSV or REST API, stores operational records in SQLite, visualizes real-time feeder and protection-zone analytics, and generates schema-validated AI Shift Handover & Root-Cause Reports using Google Gemini.



Live Demo


Interactive Control-Room Dashboard (Streamlit Cloud): https://fde-grid-api-q3ef4kwsgbz9a7udkzfce.streamlit.app

Backend REST API & Swagger Docs (Render): https://fde-grid-api.onrender.com/docs (update if your Render URL differs)



System Architecture

flowchart LR
    A[Substation Engineer / CSV Tripping Logs] --> B[Streamlit Control-Room Dashboard]
    B -->|POST /faults/upload-csv| C[FastAPI Backend on Render]
    B -->|GET /faults & /faults/summary| C
    B -->|GET /faults/ai-report| C
    C <-->|SQLAlchemy ORM| D[(SQLite Database)]
    C -->|Structured JSON Schema + Retry/Fallback| E[Gemini 2.5 Flash / Flash-Lite]
    E -->|Validated ShiftHandoverReport| C
    C -->|JSON + Formatted Report| B


Key Production Engineering Features


Deterministic + Generative Hybrid Pipeline:
All tripping counts, feeder breakdowns, and protection-zone aggregations are computed deterministically via SQL/Python (GET /faults/summary)—preventing LLM arithmetic hallucinations.

Schema-Enforced Structured Outputs:
Uses Pydantic (ShiftHandoverReport) with Gemini's response_schema to guarantee consistent JSON fields (shift_severity, executive_summary, critical_feeders, relay_operation_review, probable_root_causes, action_checklist).

Resilient LLM Inference (Retry + Model Fallback):
Automatically retries transient 503 UNAVAILABLE / 429 API spikes with backoff and falls back seamlessly from gemini-2.5-flash to gemini-2.5-flash-lite, returning model_used for observability.

Zero-Downtime Demo Auto-Seeding:
Uses FastAPI's lifespan startup hook to automatically seed realistic 400kV/220kV Dhule substation tripping records if the container restarts with an empty SQLite database.



Core API Endpoints

Method	Endpoint	Description
GET	/	Service & database health check
GET	/faults	Retrieve all logged fault events (supports ?zone=Zone 1 filter)
POST	/faults	Log a single validated FaultEvent record
POST	/faults/upload-csv	Bulk ingest tripping logs from a .csv file with header normalization
GET	/faults/summary	Aggregated fault metrics by feeder, protection zone, relay, and status
GET	/faults/ai-report	Generate structured JSON & Markdown Shift Handover Report via Gemini
DELETE	/faults/{fault_id}	Delete a specific fault record by ID


Tech Stack


Backend: Python, FastAPI, Pydantic v2, SQLAlchemy, Pandas

Database: SQLite (grid_faults.db)

AI / LLM: Google GenAI SDK (google-genai), gemini-2.5-flash, gemini-2.5-flash-lite

Frontend: Streamlit

Deployment: Render (API) + Streamlit Community Cloud (Dashboard)



Local Setup

# 1. Clone the repository
git clone https://github.com/u2abhijit-max/fde-grid-api.git
cd fde-grid-api

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Gemini API key
export GEMINI_API_KEY="your_api_key_here"

# 4. Run the FastAPI backend
uvicorn main:app --reload

# 5. In a second terminal, launch the Streamlit dashboard
streamlit run dashboard.py


Roadmap


 Phase 1: FastAPI + SQLite CRUD, CSV ingestion, Render + Streamlit deployment, auto-seeding, retry/fallback, Structured JSON outputs

 Phase 2: Production RAG over 400kV Protection & Relay SOP manuals with source citations

 Phase 3: Multi-tool AI Agent (live SQL fault queries + SOP retrieval) & automated eval suite
