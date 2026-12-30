FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements-baseline.txt requirements-phase1b.txt requirements-explainability.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements-explainability.txt && \
    pip install pandas pyarrow pydantic python-multipart psutil PyYAML

COPY ml ./ml
COPY backend ./backend
COPY scripts ./scripts
COPY configs ./configs

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "backend.app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
