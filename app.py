"""
Ford RAG Chat Application
Stack: FastAPI + Qdrant (dense) + BM25 (sparse) + Lightweight Reranker + Gemini Flash
"""

import os
import sys
import json
import math
import asyncio
import datetime
import logging
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
GEMINI_API_KEY   = os.environ.get("GEMINI_API_KEY")
QDRANT_URL       = os.environ.get("QDRANT_URL")
QDRANT_API_KEY   = os.environ.get("QDRANT_API_KEY")
COLLECTION_NAME  = "Cybersecurity"
EMBEDDING_MODEL  = "models/gemini-embedding-001"
GENERATION_MODEL = "models/gemini-2.5-flash-lite"   # Fastest Gemini model

DENSE_TOP_K  = 20   # Retrieve more, rerank down
BM25_TOP_K   = 20
FINAL_TOP_K  = 5    # After reranking, send top 5 to LLM
MAX_QUERY_LEN = 2000  # Max characters for a user query

# RRF constant (higher = less weight on rank differences)
RRF_K = 60

# Resolve the directory this file lives in so relative paths are always correct
BASE_DIR = Path(__file__).parent.resolve()

# ── Validate required environment variables ────────────────────────────────────
_missing = [k for k, v in {"GEMINI_API_KEY": GEMINI_API_KEY, "QDRANT_URL": QDRANT_URL, "QDRANT_API_KEY": QDRANT_API_KEY}.items() if not v]
if _missing:
    log.error("Missing required environment variables: %s", ", ".join(_missing))
    sys.exit(1)

# ── Chat Log ──────────────────────────────────────────────────────────────────
LOG_FILE = os.environ.get("CHAT_LOG_FILE", str(BASE_DIR / "chat_logs.jsonl"))

def write_chat_log(query: str, answer: str, sources: List[Dict], elapsed: float):
    """Append a single Q&A turn to the JSONL log file."""
    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "query": query,
        "answer": answer,
        "sources": sources,
        "latency_s": round(elapsed, 3),
    }
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as e:
        log.warning("Could not write chat log: %s", e)

# ── Clients ───────────────────────────────────────────────────────────────────
try:
    genai.configure(api_key=GEMINI_API_KEY)
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
except Exception as e:
    log.error("Failed to initialise API clients: %s", e)
    sys.exit(1)

# ── In-memory BM25 Index ──────────────────────────────────────────────────────
class BM25Index:
    """Lightweight BM25 built from Qdrant payload data."""
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b  = b
        self.corpus: List[Dict] = []        # [{id, text, payload}]
        self.tf:     List[Dict] = []        # term frequencies per doc
        self.df:     Dict[str, int] = {}    # doc frequency
        self.idf:    Dict[str, float] = {}  # IDF cache
        self.avgdl: float = 0.0
        self.n_docs: int  = 0

    def tokenize(self, text: str) -> List[str]:
        import re
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def build(self, docs: List[Dict]):
        """docs: list of {id, text, payload}"""
        self.corpus = docs
        self.n_docs = len(docs)
        total_len   = 0

        # Build TF
        for doc in docs:
            tokens = self.tokenize(doc["text"])
            total_len += len(tokens)
            freq: Dict[str, int] = defaultdict(int)
            for t in tokens:
                freq[t] += 1
            self.tf.append(dict(freq))
            for t in set(tokens):
                self.df[t] = self.df.get(t, 0) + 1

        self.avgdl = total_len / self.n_docs if self.n_docs else 1.0

        # Pre-compute IDF
        for term, df in self.df.items():
            self.idf[term] = math.log(
                (self.n_docs - df + 0.5) / (df + 0.5) + 1
            )

    def search(self, query: str, top_k: int = 20) -> List[Dict]:
        if not self.corpus:
            return []
        q_tokens = self.tokenize(query)
        scores   = []

        for i, (doc, tf_map) in enumerate(zip(self.corpus, self.tf)):
            score = 0.0
            dl    = sum(tf_map.values())
            for t in q_tokens:
                if t not in tf_map:
                    continue
                f   = tf_map[t]
                idf = self.idf.get(t, 0.0)
                numerator   = f * (self.k1 + 1)
                denominator = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                score += idf * numerator / denominator
            if score > 0:
                scores.append({"index": i, "score": score, "doc": doc})

        scores.sort(key=lambda x: x["score"], reverse=True)
        return scores[:top_k]

bm25 = BM25Index()
bm25_loaded = False

async def load_bm25():
    """Scroll through Qdrant and build the BM25 index once at startup."""
    global bm25_loaded
    log.info("[BM25] Building index from Qdrant...")
    docs = []
    offset = None

    try:
        while True:
            result, next_offset = qdrant.scroll(
                collection_name=COLLECTION_NAME,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in result:
                p = point.payload or {}
                text = (
                    f"Section: {p.get('section', '')}\n"
                    f"Heading: {p.get('heading', '')}\n"
                    f"{p.get('text', '')}"
                )
                docs.append({"id": point.id, "text": text, "payload": p})

            if next_offset is None:
                break
            offset = next_offset

        bm25.build(docs)
        bm25_loaded = True
        log.info("[BM25] Index built with %d documents.", len(docs))
    except Exception as e:
        log.error("[BM25] Failed to build index: %s. Starting without BM25 (dense-only search).", e)
        # App continues running — hybrid search degrades gracefully to dense-only

# ── Startup / Lifespan ─────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    await load_bm25()
    yield

app = FastAPI(title="Ford RAG Chat", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Hybrid Search ──────────────────────────────────────────────────────────────
def embed_query(query: str) -> List[float]:
    try:
        response = genai.embed_content(
            model=EMBEDDING_MODEL,
            content=query,
            task_type="RETRIEVAL_QUERY",
        )
        return response["embedding"]
    except Exception as e:
        log.error("embed_query failed: %s", e)
        raise HTTPException(status_code=502, detail=f"Embedding service error: {e}")

def rrf_fuse(
    dense_hits: List[Dict],   # [{id, score, payload}]
    sparse_hits: List[Dict],  # [{id, score, doc}]
    k: int = RRF_K,
) -> List[Dict]:
    """Reciprocal Rank Fusion."""
    scores: Dict[Any, float] = defaultdict(float)
    payloads: Dict[Any, Dict] = {}

    for rank, hit in enumerate(dense_hits):
        doc_id = hit["id"]
        scores[doc_id]   += 1.0 / (k + rank + 1)
        payloads[doc_id]  = hit["payload"]

    for rank, hit in enumerate(sparse_hits):
        doc_id = hit["doc"]["id"]
        scores[doc_id]   += 1.0 / (k + rank + 1)
        if doc_id not in payloads:
            payloads[doc_id] = hit["doc"]["payload"]

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"id": did, "score": sc, "payload": payloads[did]} for did, sc in ranked]

def lightweight_rerank(query: str, candidates: List[Dict], top_k: int = FINAL_TOP_K) -> List[Dict]:
    """
    Lightweight cross-encoder style reranker using keyword overlap + section boost.
    No extra API call — pure Python, sub-millisecond.
    """
    import re
    q_tokens = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
    results  = []

    for cand in candidates:
        p    = cand["payload"]
        text = f"{p.get('section','')} {p.get('subsection','')} {p.get('heading','')} {p.get('text','')}"
        d_tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))

        overlap  = len(q_tokens & d_tokens)
        jaccard  = overlap / max(1, len(q_tokens | d_tokens))

        # Boost if query terms appear in heading/subsection (precision signal)
        heading_text = f"{p.get('heading','')} {p.get('subsection','')}".lower()
        h_tokens     = set(re.findall(r"[a-zA-Z0-9]+", heading_text))
        heading_hit  = len(q_tokens & h_tokens) / max(1, len(q_tokens))

        final_score = cand["score"] * 0.6 + jaccard * 0.3 + heading_hit * 0.1
        results.append({**cand, "rerank_score": final_score})

    results.sort(key=lambda x: x["rerank_score"], reverse=True)
    return results[:top_k]

def hybrid_search(query: str) -> List[Dict]:
    # 1. Dense (semantic) search
    qvec = embed_query(query)
    dense_results = qdrant.search(
        collection_name=COLLECTION_NAME,
        query_vector=qvec,
        limit=DENSE_TOP_K,
        with_payload=True,
    )
    dense_hits = [
        {"id": r.id, "score": r.score, "payload": r.payload}
        for r in dense_results
    ]

    # 2. Sparse (BM25) search
    sparse_hits = bm25.search(query, top_k=BM25_TOP_K) if bm25_loaded else []

    # 3. RRF fusion
    fused = rrf_fuse(dense_hits, sparse_hits)

    # 4. Lightweight rerank
    reranked = lightweight_rerank(query, fused, top_k=FINAL_TOP_K)

    return reranked

# ── Generation / Agent ───────────────────────────────────────────────────────────
from agent import AgentSession

# Global active sessions store (in-memory for demo purposes)
active_sessions = {}

# ── API Models ─────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_LEN)
    session_id: str = Field(default="default_user", max_length=128)

class ApproveRequest(BaseModel):
    session_id: str
    tool_name: str
    args: Dict[str, Any]
    approved: bool

# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    html_path = BASE_DIR / "index.html"
    try:
        return html_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="index.html not found")

@app.post("/chat")
async def chat(req: ChatRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    if len(req.query) > MAX_QUERY_LEN:
        raise HTTPException(status_code=400, detail=f"Query too long (max {MAX_QUERY_LEN} characters).")
        
    sid = req.session_id
    if sid not in active_sessions:
        active_sessions[sid] = AgentSession(hybrid_search_fn=hybrid_search, session_id=sid)
    
    agent = active_sessions[sid]

    async def event_stream():
        try:
            async for event_type, data, meta in agent.send_message(text=req.query):
                if event_type == "text":
                    escaped = data.replace("\n", "\\n")
                    yield f"data: [TEXT]{escaped}\n\n"
                elif event_type == "tool_reasoning":
                    escaped = data.replace("\n", "\\n")
                    yield f"data: [REASONING]{escaped}\n\n"
                elif event_type == "tool_result":
                    escaped = str(data).replace("\n", "\\n")
                    yield f"data: [RESULT]{escaped}\n\n"
                elif event_type == "sources":
                    # data is already a JSON string — send as-is
                    yield f"data: [SOURCES]{data}\n\n"
                elif event_type == "pending_approval":
                    payload = json.dumps({"tool_name": data, "args": meta, "session_id": sid})
                    yield f"data: [APPROVAL_NEEDED]{payload}\n\n"
                    return

            yield "data: [DONE]\n\n"
        except Exception as e:
            log.error("SSE /chat error: %s", e)
            yield f"data: [ERROR]{str(e)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.post("/approve_action")
async def approve_action(req: ApproveRequest):
    sid = req.session_id
    if sid not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
        
    agent = active_sessions[sid]
    
    async def event_stream():
        try:
            async for event_type, data, meta in agent.continue_after_approval(req.tool_name, req.args, req.approved):
                if event_type == "text":
                    escaped = data.replace("\n", "\\n")
                    yield f"data: [TEXT]{escaped}\n\n"
                elif event_type == "tool_reasoning":
                    escaped = data.replace("\n", "\\n")
                    yield f"data: [REASONING]{escaped}\n\n"
                elif event_type == "tool_result":
                    escaped = str(data).replace("\n", "\\n")
                    yield f"data: [RESULT]{escaped}\n\n"
                elif event_type == "sources":
                    yield f"data: [SOURCES]{data}\n\n"
                elif event_type == "pending_approval":
                    payload = json.dumps({"tool_name": data, "args": meta, "session_id": sid})
                    yield f"data: [APPROVAL_NEEDED]{payload}\n\n"
                    return
            yield "data: [DONE]\n\n"
        except Exception as e:
            log.error("SSE /approve_action error: %s", e)
            yield f"data: [ERROR]{str(e)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.get("/audit_logs")
async def get_logs(limit: int = 50):
    from memory import get_audit_logs
    return get_audit_logs(limit)

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "bm25_loaded": bm25_loaded,
        "bm25_docs": bm25.n_docs,
        "models": {
            "embedding": EMBEDDING_MODEL,
        },
    }
