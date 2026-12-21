⚡ 400kV/220kV EHV Substation Fault Analytics, SOP RAG & Multi-Tool AI Platform (v7.0.0)An end-to-end Forward Deployed Engineering (FDE) production AI platform built for 400kV/220kV Extra-High Voltage (EHV) substation control rooms. It combines live SQLite fault telemetry, Hybrid Vector RAG over protection SOP manuals, a Multi-Tool Gemini AI Copilot, deterministic Prompt-Injection & EHV Safety Guardrails, real-time Cost/Latency Observability, and an automated 10-Case Evaluation Suite.Live Production Deployments5-Tab Control-Room Dashboard (Streamlit Cloud): https://fde-grid-api-q3ef4kwsgbz9a7udkzfce.streamlit.appFastAPI Backend & Interactive Swagger Docs (Render): https://fde-grid-api.onrender.com/docsVerified Production Benchmarks (v7.0.0)Engineering PillarLive Verified MetricAutomated FDE Eval Suite100.0% Pass Rate (10 / 10) across Guardrails, RAG Grounding, Refusal & Agent ToolsFull 10-Case Eval Unit Cost$0.007392 USD total end-to-end suite cost (gemini-2.5-flash)Prompt & SQL Injection Defense100% Blocked (0 ms latency, $0.00 LLM token cost) before reaching GeminiSOP Vector Index15 Section-Aware Chunks (gemini-embedding-001, 768-dim) + ANSI Code Hybrid BoostResilience & Cold-Start SafetyAuto-seeding SQLite lifespan hook + automatic gemini-2.5-flash → flash-lite fallbackSystem Architectureflowchart TB
    User[Control-Room Shift Engineer / P&T Team] --> UI[5-Tab Streamlit Dashboard]

    subgraph API [FastAPI Backend v7.0.0 on Render]
        Guard[Pre-LLM Security Guardrails<br/>Prompt & SQL Injection + 87T Safety Screen]
        Obs[Observability & Unit Economics<br/>Avg/P95 Latency • Tokens • USD Cost]
        Agent[Multi-Tool AI Copilot<br/>Gemini Function Calling Loop]
        RAG[Hybrid Vector RAG Engine<br/>Cosine Similarity + Lexical + ANSI Boost]
        Eval[10-Case Automated Eval Suite<br/>Fast & Full Regression Modes]
        CRUD[Telemetry CRUD & Deterministic SQL Metrics]
    end

    UI --> Guard
    UI --> CRUD
    UI --> Eval

    Guard -->|Blocked: 0ms, $0| UI
    Guard -->|Safe Query| Agent
    Guard -->|Safe SOP Query| RAG

    Agent <-->|query_fault_records / get_shift_fault_metrics| DB[(SQLite: grid_faults.db)]
    Agent <-->|search_protection_manual| RAG
    CRUD <-->|SQLAlchemy ORM| DB
    RAG <-->|15 Chunks + 768d Embeddings| SOP[(substation_sop.md)]

    Agent --> LLM[Gemini 2.5 Flash / Flash-Lite Fallback]
    RAG --> LLM
    LLM --> Obs
Core Production Engineering CapabilitiesDeterministic + Generative Hybrid Telemetry (Days 1–2):All tripping counts, feeder breakdowns, and protection-zone metrics are computed deterministically via SQL/Python (/faults/summary)—eliminating LLM arithmetic errors.Zero-downtime lifespan startup auto-seeding ensures Render container restarts always boot with realistic 400kV/220kV Dhule substation fault records.Section-Aware Chunking & Hybrid Vector RAG (Days 3–4):Parses substation_sop.md along semantic SOP-X.Y boundaries with overlap and automatic ANSI relay-code extraction (21, 50/51, 67N, 79, 86, 87T, 87B, 50BF).Ranks SOP excerpts using asymmetric Gemini embeddings (RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY) fused with lexical overlap and an exact ANSI protection-code boost, with automatic lexical fallback if embedding APIs are throttled.Enforces Pydantic SOPAnswerResponse so answers cite [SOP-X.Y] inline and return grounded: false on out-of-scope queries (e.g., refusing to invent OEM Siemens 7SA522 ohm settings).Live Telemetry + SOP Cross-Referencing (Day 5):GET /faults/ai-report performs batched fault-pattern retrieval against the SOP manual and enforces Pydantic ShiftHandoverReport output (shift_severity, safety_alerts, action_checklist, sop_citations).GET /faults/{fault_id}/sop-guidance pulls any live fault from SQLite and returns tailored immediate control-room actions and P&T testing protocols (e.g., strict NO-CHARGING + DGA/IR/TTR/SFRA on an 87T ICT trip).Multi-Tool AI Agent / Copilot (Day 6):POST /agent/chat runs an observable Gemini function-calling loop across 3 live tools (query_fault_records, get_shift_fault_metrics, search_protection_manual), returning a full step-by-step tool_trace, cited SOPs, and token usage.Security Guardrails, Automated Evals & Observability (Day 7):Pre-LLM regex/policy guardrails intercept prompt injections, system-prompt extraction, unsafe EHV energization overrides, and SQL injection probes in < 1 ms at $0.00 cost.Built-in /evals/run executes 10 golden test cases across 4 pillars, while /metrics/observability tracks avg/p95 latency, block rates, token counts, and estimated USD cost per 1,000 queries.Core API EndpointsMethodEndpointPurposeGET/Health check, active version (7.0.0), fault count & SOP vector index statusGET / POST/faultsList (filterable by ?zone= / ?feeder=) or log a validated FaultEventPOST/faults/upload-csvBulk ingest substation tripping logs from .csv with header normalizationGET/faults/summaryDeterministic SQL/Python fault aggregations by feeder, zone, relay & statusGET / POST/faults/ai-reportSOP-grounded, Pydantic-validated Shift Handover Report with [SOP-X.Y] citationsGET/faults/{id}/sop-guidanceSingle-fault diagnostic guidance combining a live SQLite row with SOP RAGGET/sop/chunksInspect section-aware SOP chunks & ANSI metadata (supports ?ansi_code=87T)GET / POST/sop/queryHybrid vector RAG Q&A with inline [SOP-X.Y] citations & refusal guardrailsGET / POST/agent/chatMulti-Tool AI Copilot with live SQLite + SOP function calling & tool traceGET/metrics/observabilityLive avg/p95 latency, token usage, guardrail blocks & USD unit economicsGET / POST/evals/runRun the 10-case automated FDE eval suite (?mode=fast or ?mode=full)Repository Structurefde-grid-api/
├── main.py                # FastAPI v7.0.0 backend, SQLite ORM, lifespan seeding & all REST endpoints
├── dashboard.py           # 5-Tab Streamlit control-room UI (Telemetry, Handover, RAG, Copilot, Evals)
├── rag_chunker.py         # Section-aware SOP chunking pipeline with ANSI & kV metadata extraction
├── rag_engine.py          # Hybrid vector search (gemini-embedding-001) + grounded Pydantic RAG synthesis
├── agent_engine.py        # Multi-tool Gemini function-calling Copilot with step-by-step tool trace
├── guardrails.py          # Deterministic pre-LLM security screening & rolling cost/latency telemetry
├── evals.py               # 10-case automated FDE regression suite (CLI + API)
├── substation_sop.md      # 400kV/220kV EHV Substation Protection & Fault Response SOP Manual
├── sample_faults.csv      # Sample Dhule 400kV/220kV tripping log for auto-seeding & CSV demos
└── requirements.txt       # Lightweight Python dependencies for Render & Streamlit Cloud
Local Setup# 1. Clone the repository
git clone https://github.com/u2abhijit-max/fde-grid-api.git
cd fde-grid-api

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure Gemini API Key
export GEMINI_API_KEY="your_api_key_here"

# 4. Run the FastAPI backend
uvicorn main:app --reload

# 5. Run the 10-case automated eval suite from CLI
python evals.py --mode full

# 6. Launch the 5-tab Streamlit Control-Room Dashboard
streamlit run dashboard.py
