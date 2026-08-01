# CloudBase 云托管（容器型）
# 构建: docker build -t novel-forge .
# 本地验证: docker run -p 8080:8080 -e DEEPSEEK_API_KEY=sk-xxx novel-forge
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载嵌入模型，避免首次请求冷启动时卡住
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5')"

RUN mkdir -p /data/novels /data/chroma /data/output /data/work && touch /data/novels/.gitkeep

COPY . .

# 入口：预热向量模型 + 启动服务
CMD python -c "from common import get_embedder; get_embedder()" && \
    uvicorn app.main:app --host 0.0.0.0 --port 8080 --timeout-keep-alive 600
