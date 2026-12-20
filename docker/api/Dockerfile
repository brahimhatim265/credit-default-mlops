FROM python:3.11-slim

# Python configuration
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

WORKDIR /app

# Install the exact project dependencies
COPY requirements.txt .

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# Copy the shared preprocessing module
COPY common/ ./common/

# Copy the API
COPY serving/ ./serving/

COPY scripts/ ./scripts/

# Copy the monitoring decision webhook
COPY monitoring/__init__.py ./monitoring/__init__.py
COPY monitoring/webhook/ ./monitoring/webhook/

# Copy the model decision thresholds
COPY configs/thresholds.yaml ./configs/thresholds.yaml

# Create persistent data directories
RUN mkdir -p /app/data/serving /app/data/feedback

EXPOSE 8000

# IMPORTANT: SQLite requires one Uvicorn worker.
CMD ["uvicorn", "serving.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
