#!/usr/bin/env bash
# ── CyberGuard AI — Local Startup Script ──────────────────────────────────────

set -e

echo ""
echo "╔══════════════════════════════════════════════╗"
echo "║   CyberGuard AI — Cybersecurity RAG Server   ║"
echo "╚══════════════════════════════════════════════╝"
echo ""

# Optional: set env vars here if not already exported
# export GEMINI_API_KEY="your_key_here"
# export QDRANT_URL="https://your-cluster.qdrant.io"
# export QDRANT_API_KEY="your_qdrant_key"

echo "[1/2] Installing dependencies..."
pip install -q -r requirements.txt

echo "[2/2] Starting server..."
echo "      → http://localhost:8000"
echo ""

uvicorn app:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload \
  --log-level info
