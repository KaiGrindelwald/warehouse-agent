FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
RUN pip install --no-cache-dir ".[ui]" "hnswlite @ git+https://github.com/KaiGrindelwald/hnswlite.git" \
    && python -m warehouse_agent.data.generate --out data/warehouse.duckdb
# Hashing embedder keeps the image small; build with sentence-transformers for dense retrieval.
ENV EMBEDDER=hashing PORT=8000
EXPOSE 8000 8501
CMD ["sh", "-c", "uvicorn warehouse_agent.api:app --host 0.0.0.0 --port ${PORT}"]
