#!/usr/bin/env bash
# 腾讯云轻量应用服务器一键部署（Ubuntu 22.04）
# 用法：上传项目后执行  bash deploy/setup.sh
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$APP_DIR"

echo "==> 1/5 安装系统依赖"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-venv python3-pip nginx

echo "==> 2/5 创建虚拟环境并安装依赖"
python3 -m venv .venv
./.venv/bin/pip install -q --upgrade pip
./.venv/bin/pip install -q -r requirements.txt
# CPU 版 torch，体积小很多（sentence-transformers 依赖）
./.venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu

echo "==> 3/5 预下载向量模型（避免首次请求卡住）"
./.venv/bin/python -c "
from sentence_transformers import SentenceTransformer
SentenceTransformer('BAAI/bge-small-zh-v1.5')
print('向量模型就绪')
"

echo "==> 4/5 配置 systemd 服务"
sudo tee /etc/systemd/system/novelforge.service >/dev/null <<EOF
[Unit]
Description=Novel Forge
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$APP_DIR
Environment="PYTHONUNBUFFERED=1"
ExecStart=$APP_DIR/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8080 --timeout-keep-alive 600
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

echo "==> 5/5 配置 Nginx 反向代理"
sudo tee /etc/nginx/sites-available/novelforge >/dev/null <<'EOF'
server {
    listen 80;
    server_name _;
    client_max_body_size 200m;
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_buffering off;          # SSE 流式必需
        proxy_read_timeout 3600s;
        proxy_send_timeout 3600s;
    }
}
EOF
sudo ln -sf /etc/nginx/sites-available/novelforge /etc/nginx/sites-enabled/novelforge
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t && sudo systemctl reload nginx

sudo systemctl daemon-reload
sudo systemctl enable --now novelforge

echo
echo "✅ 部署完成"
echo "   访问：http://$(curl -s ifconfig.me 2>/dev/null || echo '你的服务器IP')"
echo "   日志：sudo journalctl -u novelforge -f"
echo "   重启：sudo systemctl restart novelforge"
echo
echo "⚠️ 别忘了：cp .env.example .env 并填入 DEEPSEEK_API_KEY，然后重启服务"
