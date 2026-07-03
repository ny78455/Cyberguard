FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (benefits from layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Copy ALL application modules ──────────────────────────────────────────────
# app.py imports agent.py, agent.py imports memory.py — all are required
COPY app.py .
COPY agent.py .
COPY memory.py .
COPY index.html .
COPY mock_data.csv .

# Expose port
EXPOSE 8000

# Environment variables (must be overridden at runtime — app will exit if missing)
ENV GEMINI_API_KEY=""
ENV QDRANT_URL=""
ENV QDRANT_API_KEY=""

# Run as non-root for basic container security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
