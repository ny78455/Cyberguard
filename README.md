# CyberGuard AI — Cybersecurity RAG Chat System

> An autonomous AI agent powered by **Hybrid RAG** (BM25 + Dense vectors + Reranker) over the **Cybersecurity Handbook for Civil Society Organizations**. Built with FastAPI, Qdrant, and Gemini Flash.

---

## Deployment Link - [cyberguard-production-af9e.up.railway.app]()

## 📌 Overview

CyberGuard AI is a production-ready, multi-tool AI agent that helps civil society organizations (NGOs, human rights groups, journalists, etc.) understand and apply cybersecurity best practices. It combines:

- **Semantic search** over a vectorized cybersecurity handbook
- **Sparse BM25 keyword search** built in-memory at startup
- **Reciprocal Rank Fusion** to merge rankings without score normalization
- **Lightweight Python reranker** for sub-millisecond relevance boosting
- **Agentic reasoning loop** (tool-calling, memory, human-in-the-loop approvals)
- **Real-time streaming UI** via Server-Sent Events (SSE)
- **Handbook citation chips** rendered beneath every AI response

---

## 🛠 Tech Stack

| Layer                   | Technology                                                                |
| ----------------------- | ------------------------------------------------------------------------- |
| **Backend**       | FastAPI + Uvicorn (async, ASGI)                                           |
| **LLM**           | Gemini 2.5 Flash Lite (`models/gemini-2.5-flash-lite`)                  |
| **Embeddings**    | Gemini Embedding 001 (`models/gemini-embedding-001`, 3072-dim)          |
| **Vector Store**  | Qdrant Cloud (HNSW approximate nearest neighbor)                          |
| **Sparse Search** | Custom in-memory BM25 index (built from Qdrant payloads at startup)       |
| **Fusion**        | Reciprocal Rank Fusion (RRF, k=60)                                        |
| **Reranker**      | Pure-Python Jaccard + heading-boost reranker (zero latency, no API calls) |
| **Agent Memory**  | SQLite via`memory.py` (audit log + long-term KV memory per session)     |
| **Frontend**      | Vanilla HTML + CSS + JS (SSE streaming, dark cybersecurity theme)         |
| **Deployment**    | Docker, Docker Compose, Railway                                           |

---

## 🏗 System Architecture

### Full Request Pipeline

```
User Query
    │
    ├──► [1] Embed Query (Gemini Embedding API)
    │         └──► Dense Vector Search (Qdrant HNSW, top-20)
    │
    ├──► [2] BM25 Tokenize + Score
    │         └──► Sparse Keyword Search (in-memory index, top-20)
    │
    ├──► [3] Reciprocal Rank Fusion (RRF, k=60)
    │         └──► Merged ranked list (up to 40 candidates)
    │
    ├──► [4] Lightweight Reranker
    │         └──► Jaccard similarity + heading boost → Top-5 chunks
    │
    └──► [5] Agent Loop (Gemini Flash + Tool Calls)
              ├── search_manual        → Hybrid search above
              ├── search_service_centers → CSV lookup
              ├── save_user_preference → SQLite memory write
              ├── get_user_preference  → SQLite memory read
              └── schedule_service     → CRITICAL (requires human approval)
                        │
                        └──► SSE Stream to Frontend
                                  ├── [TEXT] — streamed answer tokens
                                  ├── [REASONING] — agent tool call info
                                  ├── [RESULT] — tool execution output
                                  ├── [SOURCES] — citation metadata → rendered as chips
                                  ├── [APPROVAL_NEEDED] — human-in-the-loop gate
                                  ├── [ERROR] — error message
                                  └── [DONE] — stream terminator
```

### BM25 Index — Startup Bootstrap

On every server start, `load_bm25()` is called inside the FastAPI lifespan:

1. **Scroll** all documents from Qdrant (500 docs/page, paginated)
2. **Tokenize** each document: `[a-zA-Z0-9]+` lowercased
3. **Compute TF** per document, **IDF** globally
4. **Cache avgdl** for BM25 length normalization
5. If Qdrant is unreachable → app starts in **dense-only mode** (graceful degradation)

---

## 📂 Project Structure

```
Cybersecurity_RAG/
│
├── app.py                  # FastAPI backend: search pipeline, SSE streaming, agent wiring
├── agent.py                # AgentSession: Gemini tool-calling loop, per-session tool map
├── memory.py               # SQLite: audit logs + long-term user memory (KV store)
├── ingestion.py            # One-time pipeline: PDF → chunks → embeddings → Qdrant upload
│
├── index.html              # Frontend: cybersecurity dark-theme UI, SSE client, citation chips
├── mock_data.csv           # Cybersecurity support centers & helplines database
│
├── requirements.txt        # Python dependencies (pinned versions)
├── Dockerfile              # Container image (python:3.11-slim)
├── docker-compose.yml      # Compose config with healthcheck
├── start.sh                # Convenience shell script for local run
│
├── .env                    # Secret credentials (never commit!)
├── .gitignore              # Excludes .env, venv, __pycache__, *.jsonl, *.db
│
├── chunks.jsonl            # Parsed PDF chunks (generated by ingestion.py)
├── embedded_chunks.jsonl   # Chunks with embedding vectors (generated by ingestion.py)
├── agent_memory.db         # SQLite database (auto-created on first run)
├── chat_logs.jsonl         # per-turn Q&A audit log (auto-appended)
│
└── [English] Cybersecurity Handbook for Civil Society Organizations.pdf
                            # Source document — 88-page handbook (NDI, 2021)
```

---

## 🤖 Agent Design

### `AgentSession` (`agent.py`)

Each user session gets its own `AgentSession` instance with:

- An isolated Gemini `ChatSession` (chat history preserved across turns)
- A **per-session `_tool_map`** dict (avoids global mutation bugs when multiple users are active)
- A `_last_sources` cache for citation streaming after `search_manual` calls

### Tool Catalog

| Tool                       | Description                                                                           | Approval |
| -------------------------- | ------------------------------------------------------------------------------------- | -------- |
| `search_manual`          | Hybrid vector search (BM25 + dense + RRF + rerank) over the cybersecurity handbook    | Auto     |
| `search_service_centers` | Fuzzy match over`mock_data.csv` — finds cybersecurity helplines, NGO security orgs | Auto     |
| `save_user_preference`   | Persists a KV pair to SQLite under the session's`user_id`                           | Auto     |
| `get_user_preference`    | Reads a KV pair from SQLite for the session                                           | Auto     |
| `schedule_service`       | Books a consultation with a support center —**requires human approval**        | 🔐 Human |

### Agentic Loop

```python
async def send_message(text / function_responses):
    response = await run_in_executor(chat.send_message)   # non-blocking
    async for event in _process_response(response):
        yield event

async def _process_response(response):
    yield ("text", ...)          # reasoning / partial answer
    for fc in function_calls:
        if critical: yield ("pending_approval", ...)   # pause for human
        else:
            result = await run_in_executor(fn(**args)) # non-blocking tool call
            yield ("tool_reasoning", ...)
            yield ("tool_result", ...)
            if tool == "search_manual":
                yield ("sources", json.dumps(payloads)) # citation data
    if function_results:
        async for event in send_message(function_responses):  # recurse
            yield event
```

All blocking calls (LLM, tools) run in `asyncio.get_event_loop().run_in_executor(None, ...)` so the FastAPI event loop is never blocked.

### Human-in-the-Loop (`schedule_service`)

When the agent decides to call `schedule_service`:

1. Server yields `[APPROVAL_NEEDED]{json}` over SSE → stream **pauses**
2. Frontend renders **Approve / Reject** buttons — tool arguments shown to user
3. User clicks → `POST /approve_action` → `continue_after_approval()` resumes the agent
4. All approvals (and rejections) are written to the SQLite audit log

---

## 🧠 Memory System (`memory.py`)

Two SQLite tables in `agent_memory.db`:

### `audit_logs`

Every tool call is logged with timestamp, tool name, arguments, reasoning, status (`success` / `error` / `rejected` / `success (approved)`), and truncated result (500 chars).

```sql
CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    tool_name TEXT,
    arguments TEXT,
    reasoning TEXT,
    status TEXT,
    result TEXT
);
```

### `long_term_memory`

Per-user KV store. Keys and values can be anything (org name, security level, preferences, etc.). Primary key is `(user_id, key)` → upsert semantics.

```sql
CREATE TABLE IF NOT EXISTS long_term_memory (
    user_id TEXT,
    key TEXT,
    value TEXT,
    timestamp TEXT,
    PRIMARY KEY (user_id, key)
);
```

Access logs at **GET `/audit_logs?limit=50`** → returns JSON array of last N actions.

---

## 📡 API Reference

### `GET /`

Returns the full chat UI (`index.html`). Path resolved relative to `app.py` using `pathlib.Path(__file__).parent`.

---

### `POST /chat`

Starts an agentic conversation turn. Returns a **Server-Sent Events** stream.

**Request body:**

```json
{
  "query": "How do I defend against phishing attacks?",
  "session_id": "user_abc123"
}
```

| Field          | Type    | Default            | Notes                                    |
| -------------- | ------- | ------------------ | ---------------------------------------- |
| `query`      | `str` | required           | 1–2000 characters                       |
| `session_id` | `str` | `"default_user"` | max 128 chars; used for memory isolation |

**SSE Event types:**

| Event prefix          | Content                               | Description                            |
| --------------------- | ------------------------------------- | -------------------------------------- |
| `[TEXT]`            | Escaped text (`\n` → `\\n`)      | Agent's answer or reasoning            |
| `[REASONING]`       | Escaped text                          | Tool call decision log                 |
| `[RESULT]`          | Escaped text                          | Raw tool output                        |
| `[SOURCES]`         | JSON array of payloads                | Handbook chunk metadata for citations  |
| `[APPROVAL_NEEDED]` | JSON`{tool_name, args, session_id}` | Pauses stream; requires human decision |
| `[ERROR]`           | Error message string                  | Non-fatal error during processing      |
| `[DONE]`            | (empty)                               | Stream terminated successfully         |

---

### `POST /approve_action`

Resumes agent after human approves or rejects a critical action.

**Request body:**

```json
{
  "session_id": "user_abc123",
  "tool_name": "schedule_service",
  "args": {"center_id": "CS-001", "date": "2025-08-15", "issue_description": "Phishing training needed"},
  "approved": true
}
```

Returns same SSE stream format as `/chat`.

---

### `GET /audit_logs?limit=50`

Returns JSON array of the last `N` audit log entries ordered by most recent first.

---

### `GET /health`

```json
{
  "status": "ok",
  "bm25_loaded": true,
  "bm25_docs": 235,
  "models": {
    "embedding": "models/gemini-embedding-001"
  }
}
```

---

## 🗄 Knowledge Base

### Source Document

**Cybersecurity Handbook for Civil Society Organizations** (NDI / Creative Commons BY-SA 4.0)

- 88 pages covering the complete organizational cybersecurity lifecycle
- Authors: Evan Summers, Sarah Moulton, Chris Doten (National Democratic Institute)

### Top-Level Topics Covered

| Chapter                     | Key Content                                                   |
| --------------------------- | ------------------------------------------------------------- |
| Building a Security Culture | Organizational buy-in, training plans, security integration   |
| Securing Accounts           | Password policy, password managers, two-factor authentication |
| Securing Devices            | Device hardening, software updates, mobile security           |
| Phishing Defense            | Identification, reporting systems, real-world case studies    |
| Secure Communications       | End-to-end encryption, Signal, ProtonMail, SecureDrop         |
| Storing Data Securely       | Cloud storage, encryption at rest, data minimization          |
| Staying Safe Online         | VPNs, HTTPS, Tor, secure browsing, social media safety        |
| Website Security            | DDoS protection, Cloudflare, uptime monitoring                |
| Physical Security           | Device locking, screen privacy, clean desk policy             |
| Incident Response           | Response plans, what to do when things go wrong               |
| Appendix                    | Recommended tools, Security Plan Starter Kit                  |

### Ingestion Pipeline (`ingestion.py`)

```
PDF → pdfplumber text extraction
    → Page-aware chunking (with section/heading detection)
    → chunks.jsonl (235 chunks)
    → Gemini embedding-001 (3072-dim vectors)
    → embedded_chunks.jsonl
    → Qdrant Cloud upload (collection: "Cybersecurity")
```

Auto-resume: if embedding is interrupted (rate limits), re-run and already-embedded chunks are skipped.

---

## 🗃 Support Centers Database (`mock_data.csv`)

12 real-world cybersecurity helplines and training organizations relevant to civil society:

| ID     | Organization                         | Specialties                                  |
| ------ | ------------------------------------ | -------------------------------------------- |
| CS-001 | Digital Defenders Hub                | Incident response, phishing defense          |
| CS-002 | Access Now Digital Security Helpline | Emergency digital security for civil society |
| CS-003 | EFF Security Support                 | Encryption, surveillance self-defense        |
| CS-004 | Freedom of the Press Foundation      | Journalist security, SecureDrop, 2FA         |
| CS-005 | Global Cyber Alliance SME Hub        | DNS security, phishing protection            |
| CS-006 | CiviCERT Network                     | Rapid response, NGO threat intelligence      |
| CS-007 | Frontline Defenders                  | Human rights defenders, physical security    |
| CS-008 | Tactical Tech Collective             | Data privacy, holistic security training     |
| CS-009 | NDI Cybersecurity Program            | Organizational security plans, culture       |
| CS-010 | Open Technology Fund Security Lab    | Security audits, VPN/password manager tools  |
| CS-011 | Internews SAFE Program               | Journalist training, phishing                |
| CS-012 | Belfer Center Cyber Readiness        | Incident response planning, assessments      |

---

## 🚀 Setup & Installation

### Prerequisites

- Python 3.10+ (or Docker)
- Google Gemini API Key → [Google AI Studio](https://aistudio.google.com/)
- Qdrant Cloud URL + API Key → [qdrant.io](https://cloud.qdrant.io/)

### 1. Clone & Configure

```bash
git clone <repo-url>
cd Cybersecurity_RAG

# Create environment file
cat > .env << EOF
GEMINI_API_KEY="your_gemini_api_key"
QDRANT_URL="https://your-cluster.us-east.aws.cloud.qdrant.io"
QDRANT_API_KEY="your_qdrant_api_key"
EOF
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

### 3. Ingest the Handbook (first time only)

```bash
# Full pipeline: PDF → chunks → vectors → Qdrant
python ingestion.py

# Or run individual stages:
python ingestion.py --stage parse    # Extract text from PDF → chunks.jsonl
python ingestion.py --stage chunk    # (if separate chunking stage)
python ingestion.py --stage embed    # Embed with Gemini → embedded_chunks.jsonl
python ingestion.py --stage upload   # Upload vectors to Qdrant
```

> **Note:** The embed stage auto-resumes. If rate-limited, just re-run and it skips already-processed chunks.

### 4. Run the Application

**Option A: Convenience Script**

```bash
chmod +x start.sh
./start.sh
```

**Option B: Direct Uvicorn**

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

**Option C: Docker Compose**

```bash
docker-compose up -d --build
# View logs:
docker-compose logs -f
```

### 5. Open the UI

Navigate to **http://localhost:8000**

The status bar (bottom-left of sidebar) will show `Handbook indexed · 235 chunks` once the BM25 index is ready.

---

## 🎯 Multi-Tool Demo Query

To see the agent use **three tools in a single turn**, click the **★ Multi-tool demo** button in the sidebar or send:

> *"My name is Alex and I manage a small NGO. Please save my name and that my security level is beginner. Then do two things: (1) Look up the top phishing prevention tips from the cybersecurity handbook. (2) Search the service center database for cybersecurity support centers located in New York and list them with contact details."*

This triggers:

1. **`save_user_preference`** — saves `name=Alex` and `role=beginner NGO manager` to SQLite memory
2. **`search_manual`** — hybrid-searches the handbook for phishing prevention content + streams citation chips
3. **`search_service_centers`** — queries `mock_data.csv` for New York-area cybersecurity support

---

## 🖥 Frontend Features

- **Dark cybersecurity terminal theme** — scanline overlay, matrix green accents, monospace fonts
- **Quick query sidebar** — 12 pre-configured cybersecurity topic shortcuts
- **★ Multi-tool demo button** — highlighted in cyan at the top of the sidebar
- **Streaming responses** — tokens appear in real-time via SSE
- **Agent action steps** — tool calls and results shown inline (collapsible)
- **Handbook citation chips** — rendered after every handbook search with section heading + page number
- **Human approval UI** — Approve / Reject buttons with tool argument preview for critical actions
- **Auto-resize textarea** — Ctrl+Enter to send
- **Health status bar** — live BM25 readiness and doc count

---

## 🔒 Security & Error Handling

| Concern                   | Mitigation                                                                                       |
| ------------------------- | ------------------------------------------------------------------------------------------------ |
| Missing env vars          | Validated at startup; app exits with clear error message                                         |
| Empty/oversized queries   | Pydantic`Field(min_length=1, max_length=2000)` + HTTP 400                                      |
| Qdrant connection failure | BM25 load wrapped in`try/except`; app runs in dense-only mode                                  |
| LLM errors                | `run_in_executor` try/except; error yielded as `[ERROR]` SSE event                           |
| Unknown tool calls        | `_tool_map.get()` with `None` guard — returns "Unknown tool" result                         |
| SQLite failures           | All DB ops wrapped; audit log failures log as WARNING, not crash                                 |
| Log file write errors     | `OSError` caught in `write_chat_log()`, logged as WARNING                                    |
| XSS in approval UI        | Tool args stored in`data-*` attributes + `addEventListener`; no inline `onclick` injection |
| Stream early exit bug     | `streamDone` flag ensures `while` loop exits after `[DONE]`                                |

---

## 📊 Performance Characteristics

| Metric                     | Value                             |
| -------------------------- | --------------------------------- |
| BM25 index build time      | ~1–2 seconds for 235 docs        |
| Dense embedding latency    | ~200–400ms (Gemini API)          |
| Qdrant HNSW search         | ~50–100ms                        |
| BM25 search                | < 1ms (in-memory)                 |
| Reranker latency           | < 1ms (pure Python Jaccard)       |
| Total retrieval pipeline   | ~300–600ms                       |
| LLM generation (streaming) | ~1–5s first token, then streamed |

---

## 🐳 Docker Deployment

### Build & Run

```bash
docker build -t cyberguard-ai .
docker run -p 8000:8000 \
  -e GEMINI_API_KEY="your_key" \
  -e QDRANT_URL="https://your.qdrant.io" \
  -e QDRANT_API_KEY="your_qdrant_key" \
  cyberguard-ai
```

### Docker Compose

```bash
# Ensure .env is populated first
docker-compose up -d --build

# Health check (waits 60s for BM25 index to build)
curl http://localhost:8000/health
```

> **Note:** The Dockerfile currently only copies `app.py` and `index.html`. For a full deployment also add `agent.py`, `memory.py`, and `mock_data.csv` to the `COPY` instructions.

---

## 📝 Environment Variables

| Variable           | Required    | Description                                                              |
| ------------------ | ----------- | ------------------------------------------------------------------------ |
| `GEMINI_API_KEY` | ✅ Yes      | Google AI Studio API key                                                 |
| `QDRANT_URL`     | ✅ Yes      | Qdrant Cloud cluster URL                                                 |
| `QDRANT_API_KEY` | ✅ Yes      | Qdrant Cloud API key                                                     |
| `CHAT_LOG_FILE`  | ❌ Optional | Path for JSONL chat log (default:`chat_logs.jsonl` next to `app.py`) |

---

## 📚 Data Sources & Credits

- **Cybersecurity Handbook for Civil Society Organizations** — National Democratic Institute (NDI), 2021. Licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Content from EFF's [Surveillance Self-Defense Guide](https://ssd.eff.org/), Tactical Tech's Holistic Security Manual, CDT, and Freedom of the Press Foundation.
- Support center database sourced from publicly-available helpline information for illustrative purposes.

---

## 📄 License

This project is for educational and research purposes. The embedded handbook is licensed CC BY-SA 4.0 by NDI. All original code in this repository is MIT licensed.
