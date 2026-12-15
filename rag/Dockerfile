# RAG service image: Chroma + local embeddings + the course material (course/)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CHROMA_DIR=/data/chroma \
    FASTEMBED_CACHE_PATH=/data/models \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

# never run as root; /data is the volume (database + downloaded models)
RUN useradd --create-home app && mkdir /data && chown app /data
USER app

EXPOSE 8001
# the first start downloads the model and indexes the course, so give it time
HEALTHCHECK --interval=10s --start-period=300s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')"
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8001"]
