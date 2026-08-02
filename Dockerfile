FROM python:3.11-slim

WORKDIR /app

# 国内镜像源，构建和运行时都快
ENV HF_ENDPOINT=https://hf-mirror.com

# CPU 版 PyTorch（~200MB，替代默认 2.5GB CUDA 版）
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 预下载嵌入模型（~100MB），容器启动即就绪，不用等健康检查超时
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-zh-v1.5'); print('模型预下载完成')"

RUN mkdir -p /data/novels /data/chroma /data/output /data/work && touch /data/novels/.gitkeep

COPY . .

EXPOSE 80

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "80", "--timeout-keep-alive", "600"]
