FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt .

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.16.0

RUN python -m pip install \
    -r requirements-runtime.txt

COPY pyproject.toml .

COPY src ./src

RUN python -m pip install --no-deps . \
    && python -m pip check

COPY alembic.ini .
COPY migrations ./migrations

RUN useradd --create-home --uid 10001 appuser

USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "cardionexus.api:app", \
     "--host", "0.0.0.0", "--port", "8000"]