# Routing API image.  Build:  docker build -t voices-router .
#                     Run:    docker run -p 8000:8000 -v $(pwd)/models:/app/models voices-router
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models HF_HOME=/app/.hf PYTHONPATH=/app/src:/app

WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY src ./src
COPY app ./app
COPY models ./models

# Bake the encoder into the image so the container works offline (skip with --build-arg PRELOAD=0)
ARG PRELOAD=1
ARG ENCODER=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RUN if [ "$PRELOAD" = "1" ]; then python -c "from sentence_transformers import SentenceTransformer as S; S('$ENCODER')"; fi

RUN useradd -m appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
