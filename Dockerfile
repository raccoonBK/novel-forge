FROM python:3.11-slim

WORKDIR /app

# CPU 版 PyTorch（~200MB，替代默认 2.5GB CUDA 版，镜像从 9GB 缩到 ~2GB）
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /data/novels /data/chroma /data/output /data/work && touch /data/novels/.gitkeep

COPY . .

EXPOSE 80

CMD python -c "from common import get_embedder; get_embedder(); print('模型就绪')" && \
    uvicorn app.main:app --host 0.0.0.0 --port 80 --timeout-keep-alive 600
