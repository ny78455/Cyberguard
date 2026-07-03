FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY index.html .

# Expose port
EXPOSE 8000

# Environment variables (override at runtime)
ENV GEMINI_API_KEY=""
ENV QDRANT_URL=""
ENV QDRANT_API_KEY=""

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info"]
