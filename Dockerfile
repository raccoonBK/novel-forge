FROM python:3.11-slim

WORKDIR /app

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    build-essential && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /data/novels /data/chroma /data/output /data/work && touch /data/novels/.gitkeep

COPY . .

EXPOSE 80

CMD python -c "from common import get_embedder; get_embedder(); print('模型就绪')" && \
    uvicorn app.main:app --host 0.0.0.0 --port 80 --timeout-keep-alive 600
