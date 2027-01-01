# The image for the API. Data and models are NOT inside: docker-compose.yml attaches them.
FROM python:3.11-slim

# libgomp1 is a system library that LightGBM and FAISS need
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app

# Install only what the API needs, in the exact versions of uv.lock.
# The query encoder runs on the CPU, so we take the much smaller CPU version of PyTorch.
COPY pyproject.toml uv.lock ./
RUN uv export --frozen --no-dev --no-hashes --no-emit-project -o versions.txt > /dev/null \
 && uv pip install --system --no-cache --torch-backend cpu -c versions.txt \
      fastapi uvicorn redis polars pyarrow numpy lightgbm faiss-cpu bm25s PyStemmer torch sentence-transformers

# Download the text model now, so the container starts fast and works offline
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# The code comes last: changing it does not repeat the slow steps above
COPY src ./src
ENV PYTHONPATH=/app/src HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "recsys_hm.api:app", "--host", "0.0.0.0", "--port", "8000"]