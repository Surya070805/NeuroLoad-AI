FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements-baseline.txt requirements-phase1b.txt requirements-explainability.txt requirements-app.txt ./
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 && \
    python -m pip install -r requirements-app.txt

COPY ml ./ml
COPY backend ./backend
COPY scripts ./scripts
COPY configs ./configs

EXPOSE 8000
CMD ["python", "-m", "scripts.serve", "--api-only", "--host", "0.0.0.0", "--uploads-dir", "artifacts/uploads"]
