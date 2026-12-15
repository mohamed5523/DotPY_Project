# MCP service image: our MCP server (notes + flashcards) over streamable HTTP
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STUDY_DATA=/data/study_data.json

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

# never run as root; /data is the volume (study_data.json)
RUN useradd --create-home app && mkdir /data && chown app /data
USER app

EXPOSE 8002
HEALTHCHECK --interval=10s --start-period=5s \
    CMD python -c "import socket; socket.create_connection(('localhost', 8002), 2)"
CMD ["python", "server.py"]
