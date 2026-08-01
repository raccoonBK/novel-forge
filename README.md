# Novel Forge · 小说文风仿写系统

从 10000 篇小说里提炼文风，用 DeepSeek 出情节，仿写出带自主去重的原创稿。

```
① 离线建库（跑一次）   清洗 → 风格指纹 → 情节骨架 → 向量入库
② 在线生成（每次用）   灵感 → 大纲 → 风格注入扩写 → 三层去重 → 成稿
```

## 快速上手（CloudBase 一键部署，推荐）

你的 WorkBuddy 已经连了 CloudBase。对 WorkBuddy 说：

> 帮我把 novel-forge 项目部署到 CloudBase 云托管，容器型，公开访问，环境变量 DEEPSEEK_API_KEY 填 sk-xxx，CPU 1 核内存 2G，最小实例数 1

部署完打开 URL，网页上传小说 zip，点「开始建库」，跑完后就能用。

详细步骤 → `deploy/夸克网盘到CloudBase完整指南.md`

## 本地开发运行（备选）

```bash
# 1. 装依赖
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt

# 2. 配 Key
cp .env.example .env && vim .env      # 填 DEEPSEEK_API_KEY

# 3. 把小说扔进 data/novels/ 然后建库
./.venv/bin/python -m ingest.pipeline --limit 20    # 先试跑 20 篇
./.venv/bin/python -m ingest.pipeline               # 确认没问题再跑全量

# 4. 启动
./.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8080
```

浏览器打开 `http://服务器IP:8080`。

## 目录说明

| 路径 | 作用 |
|---|---|
| `config.py` | 所有可调参数（去重阈值、模型、路径），改 `.env` 即可覆盖 |
| `common.py` | 文本清洗、切分、向量模型、Chroma、SQLite 状态表 |
| `ingest/pipeline.py` | 建库流水线，支持断点续传，纯本地零 API 成本 |
| `dedup/checker.py` | 三层去重 |
| `engine/generator.py` | 大纲生成 + 风格检索 + 逐段扩写 + 去重回路 |
| `train/build_dataset.py` | 反向蒸馏构造微调数据集（可选） |
| `train/run_lora.sh` | GPU 机器上一键 LoRA 微调（可选） |
| `app/` | FastAPI 后端 + 网页界面 |
| `deploy/setup.sh` | 腾讯云一键部署 |

## 三层去重怎么work

| 层 | 拦什么 | 阈值参数 | 触发后 |
|---|---|---|---|
| 层1 向量相似度 | 整段语义跟某篇小说太像 | `DEDUP_VECTOR_THRESHOLD` 默认 0.86 | 该段重写 |
| 层2 情节序列 | 连续 3 个情节点撞同一部作品 | `DEDUP_PLOT_RUN_LENGTH` 默认 3 | 大纲重构 |
| 层3 原文 n-gram | 连续 13 字与原文一模一样 | `DEDUP_NGRAM_N` 默认 13 | 该段重写 |

层3 只对层1 检索回来的候选原文做精确比对——避免为一万篇小说维护巨型倒排表，
这是本系统能在 2 核 4G 小服务器上跑起来的关键。

觉得太严就调大阈值，觉得放水就调小。三个参数都在 `.env` 里。

## 文风怎么指定

网页「目标文风」输入框支持三种写法：

1. **库内作者名或书名** —— 精确过滤，只用该作者的段落做范文（效果最好）
2. **文风描述** —— 如「苍凉细腻，多用意象」，语义检索库内最接近的段落
3. **留空** —— 由灵感内容自动匹配风格

## 可选：本地模型微调

RAG 风格注入已能达到不错效果。如果想更进一步：

```bash
# 在应用服务器上构造数据（调 DeepSeek，3000 条约 ¥3-8）
./.venv/bin/python -m train.build_dataset --samples 3000

# 把 train/style_pairs.json 传到 GPU 机器，执行
bash train/run_lora.sh

# 训练完起推理服务，然后在 .env 打开 LOCAL_MODEL_ENABLED=true
```

⚠️ GPU 按小时租，训练完立刻销毁实例。

## 成本

| 项目 | 费用 |
|---|---|
| 应用服务器（2核4G轻量） | ¥50-80/月 |
| 建库 10000 篇 | ¥0（纯本地计算） |
| 生成一篇 6000 字 | ¥0.1-0.3 |
| 可选：微调一次 | ¥30-80（GPU 按小时） |

## 常见问题

**建库很慢？** 向量化是 CPU 密集型，10000 篇预计 4-8 小时。用 `nohup ... &` 后台跑，
支持断点续传，中断了重跑会自动跳过已完成的。

**生成卡住不动？** 检查 `sudo journalctl -u novelforge -f`。多半是 API Key 没配或余额不足。

**去重老是拦截？** 说明你的库里有大量同质化作品。调大 `DEDUP_VECTOR_THRESHOLD` 到 0.90 试试。

**想加新小说？** 直接扔进 `data/novels/` 再跑一次 `ingest.pipeline`，增量入库。
