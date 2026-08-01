"""构造微调数据集：把小说原文反向蒸馏成「中性梗概 → 该作者写法」的样本对。

原理：让 DeepSeek 把一段真实小说压缩成不带文风的中性梗概，
      再把 (梗概 → 原文) 作为训练对。模型学的是"怎么写"，不是"写什么"。

用法:
    python -m train.build_dataset --samples 3000            # 全库随机采样
    python -m train.build_dataset --author 张三 --samples 500  # 只学某个作者
    python -m train.build_dataset --samples 200 --dry        # 不调 API，看看采样结果

成本参考：deepseek-chat 反向蒸馏 3000 条约 ¥3-8。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from tqdm import tqdm

from common import STYLE_COLL, get_collection, get_db
from config import settings

SYSTEM = """你是文本分析助手。把用户给出的小说片段压缩成一段"中性梗概"。
要求：
1. 只保留发生了什么（人物动作、事件、场景要素），去掉一切文风痕迹
2. 用最平实的书面语，不用比喻、不用修辞、不渲染情绪
3. 60-120 字，只输出梗概本身"""

INSTRUCTION = "用给定文风把下面的梗概扩写成小说片段。\n\n梗概：{summary}"


async def distill(client: httpx.AsyncClient, text: str, sem: asyncio.Semaphore) -> str | None:
    async with sem:
        for _ in range(3):
            try:
                r = await client.post("/chat/completions", json={
                    "model": settings.model_prose,
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": text[:1500]}],
                    "temperature": 0.3,
                })
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                await asyncio.sleep(3)
        return None


def sample_chunks(n: int, author: str | None) -> list[dict]:
    coll = get_collection(STYLE_COLL)
    total = coll.count()
    if total == 0:
        raise SystemExit("向量库为空，请先运行 python -m ingest.pipeline")
    where = {"author": author} if author else None
    got = coll.get(where=where, limit=min(total, max(n * 4, n)), include=["documents", "metadatas"])
    pool = [{"text": d, "meta": m} for d, m in zip(got["documents"], got["metadatas"])
            if 300 <= len(d) <= 1400]
    random.shuffle(pool)
    # 每部作品最多取 8 段，保证覆盖面
    out, seen = [], {}
    for item in pool:
        nid = item["meta"].get("novel_id")
        if seen.get(nid, 0) >= 8:
            continue
        seen[nid] = seen.get(nid, 0) + 1
        out.append(item)
        if len(out) >= n:
            break
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--author", type=str, default=None)
    ap.add_argument("--out", type=str, default=str(Path(__file__).parent / "style_pairs.json"))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dry", action="store_true", help="只采样不调 API")
    args = ap.parse_args()

    items = sample_chunks(args.samples, args.author)
    print(f"采样 {len(items)} 段"
          + (f"（作者：{args.author}）" if args.author else "（全库）"))

    if args.dry:
        for it in items[:3]:
            print("---", it["meta"].get("title"), "---\n", it["text"][:200])
        return

    if not settings.deepseek_api_key:
        raise SystemExit("请先在 .env 配置 DEEPSEEK_API_KEY")

    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(
        base_url=settings.deepseek_base_url,
        headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
        timeout=120,
    ) as client:
        tasks = [distill(client, it["text"], sem) for it in items]
        summaries = []
        for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="反向蒸馏"):
            summaries.append(await coro)

    dataset = []
    for it, summ in zip(items, summaries):
        if not summ:
            continue
        meta = it["meta"]
        dataset.append({
            "instruction": INSTRUCTION.format(summary=summ),
            "input": f"目标文风：《{meta.get('title', '')}》{meta.get('author', '')}"
                     f"（节奏{meta.get('pacing', '')}，对话占比{meta.get('dialogue_ratio', '')}）",
            "output": it["text"],
        })

    Path(args.out).write_text(json.dumps(dataset, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✅ 写入 {len(dataset)} 条 → {args.out}")
    print("下一步：bash train/run_lora.sh")


if __name__ == "__main__":
    asyncio.run(main())
