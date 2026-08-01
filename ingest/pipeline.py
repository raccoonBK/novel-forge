"""数据入库流水线：清洗 → 风格指纹 → 情节骨架 → 向量化 → 入库。

用法:
    python -m ingest.pipeline                 # 处理 data/novels 下全部文件
    python -m ingest.pipeline --limit 20      # 先试跑 20 篇
    python -m ingest.pipeline --dir /path/to/novels

特性:
    - 断点续传：已入库的文件自动跳过，可随时中断重跑
    - 自动编码检测（GBK/GB18030/UTF-8 混杂也能处理）
    - 全程无 API 调用，零成本，纯本地计算
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import chardet
from tqdm import tqdm

from common import (
    PLOT_COLL, STYLE_COLL, chunk_text, cjk_len, clean_text, embed,
    get_collection, get_db, sha1, split_sentences,
)
from config import settings

SUPPORTED = {".txt", ".md"}


# ---------------------------------------------------------------- 读取

def read_novel(path: Path) -> str:
    raw = path.read_bytes()
    enc = (chardet.detect(raw[:80_000]).get("encoding") or "utf-8").lower()
    if enc in ("gb2312", "gbk"):
        enc = "gb18030"
    try:
        return raw.decode(enc, errors="ignore")
    except (LookupError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="ignore")


def guess_title_author(path: Path, text: str) -> tuple[str, str]:
    stem = path.stem
    # 常见命名: 《书名》作者xxx / 书名 - 作者 / 书名_作者
    m = re.match(r"《?(.+?)》?\s*[-_—by作者：:]+\s*(.+)$", stem)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    m = re.search(r"作者[:：]\s*(\S+)", text[:500])
    return stem, (m.group(1) if m else "未知")


# ---------------------------------------------------------------- 风格指纹

DIALOG_RE = re.compile(r'"[^"\n]{2,}"')


def style_features(text: str) -> dict:
    sents = split_sentences(text)
    if not sents:
        return {}
    lens = [len(s) for s in sents]
    avg_len = sum(lens) / len(lens)
    dialog_chars = sum(len(m.group()) for m in DIALOG_RE.finditer(text))
    dialogue_ratio = round(dialog_chars / max(len(text), 1), 3)
    paras = [p for p in text.split("\n") if p.strip()]
    avg_para = sum(len(p) for p in paras) / max(len(paras), 1)
    short_ratio = sum(1 for l in lens if l <= 12) / len(lens)
    # 节奏：短句多且段落短 → 快
    pace_score = short_ratio * 0.6 + (1 - min(avg_para / 300, 1)) * 0.4
    pacing = "fast" if pace_score > 0.55 else ("slow" if pace_score < 0.3 else "medium")
    exclaim = (text.count("！") + text.count("!")) / max(len(sents), 1)
    ellipsis = text.count("…") / max(len(sents), 1)
    return {
        "sentence_length_avg": round(avg_len, 1),
        "dialogue_ratio": dialogue_ratio,
        "avg_paragraph_len": round(avg_para, 1),
        "short_sentence_ratio": round(short_ratio, 3),
        "pacing": pacing,
        "exclaim_per_sent": round(exclaim, 3),
        "ellipsis_per_sent": round(ellipsis, 3),
    }


def style_card(title: str, author: str, feats: dict) -> str:
    """给 LLM 看的一句话风格卡。"""
    return (
        f"《{title}》({author}) 平均句长{feats.get('sentence_length_avg', '?')}字, "
        f"对话占比{feats.get('dialogue_ratio', '?')}, 节奏{feats.get('pacing', '?')}, "
        f"短句率{feats.get('short_sentence_ratio', '?')}"
    )


# ---------------------------------------------------------------- 情节骨架

def plot_points(text: str, n_segments: int = 24) -> list[str]:
    """启发式情节点抽取：把全文均分为 N 段，每段取信息量最高的句子做代表。
    零成本方案；如需更精细可在 train/build_dataset.py 中用 LLM 升级。"""
    sents = split_sentences(text)
    if len(sents) < n_segments * 2:
        return []
    seg = max(len(sents) // n_segments, 1)
    points = []
    for i in range(0, len(sents), seg):
        block = sents[i : i + seg]
        # 信息量代理：含专名/动作词多的长句（用长度×非重复字比例近似）
        best = max(block, key=lambda s: len(set(s)) * 0.6 + len(s) * 0.4)
        best = best.strip()
        if 8 <= len(best) <= 120:
            points.append(best)
        if len(points) >= n_segments:
            break
    return points


# ---------------------------------------------------------------- 主流程

def process_one(path: Path, db) -> str:
    text = clean_text(read_novel(path))
    if cjk_len(text) < settings.min_novel_chars:
        return "skipped_too_short"

    novel_id = sha1(str(path.name) + str(len(text)))[:16]
    row = db.execute("SELECT status FROM novels WHERE novel_id=?", (novel_id,)).fetchone()
    if row and row[0] == "done":
        return "already_done"

    title, author = guess_title_author(path, text)
    feats = style_features(text)

    # 1) 风格样本块 → STYLE_COLL
    chunks = chunk_text(text)
    if not chunks:
        return "skipped_no_chunks"
    style_coll = get_collection(STYLE_COLL)
    B = 128
    for i in range(0, len(chunks), B):
        batch = chunks[i : i + B]
        style_coll.upsert(
            ids=[f"{novel_id}-c{i + j}" for j in range(len(batch))],
            embeddings=embed(batch),
            documents=batch,
            metadatas=[
                {"novel_id": novel_id, "title": title, "author": author,
                 "pacing": feats.get("pacing", "medium"),
                 "dialogue_ratio": feats.get("dialogue_ratio", 0.0),
                 "sent_len": feats.get("sentence_length_avg", 0.0)}
                for _ in batch
            ],
        )

    # 2) 情节点 → PLOT_COLL
    points = plot_points(text)
    if points:
        plot_coll = get_collection(PLOT_COLL)
        plot_coll.upsert(
            ids=[f"{novel_id}-p{k}" for k in range(len(points))],
            embeddings=embed(points),
            documents=points,
            metadatas=[{"novel_id": novel_id, "title": title, "pos": k} for k in range(len(points))],
        )

    db.execute(
        "INSERT OR REPLACE INTO novels(novel_id,path,title,author,chars,status,features) "
        "VALUES(?,?,?,?,?,?,?)",
        (novel_id, str(path), title, author, len(text), "done", json.dumps(feats, ensure_ascii=False)),
    )
    db.commit()
    return "done"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default=str(settings.novels_dir))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.dir)
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"[!] {root} 下没有 .txt/.md 文件")
        return

    db = get_db()
    stats: dict[str, int] = {}
    for path in tqdm(files, desc="入库", unit="篇"):
        try:
            r = process_one(path, db)
        except Exception as e:  # noqa: BLE001
            r = "error"
            db.execute(
                "INSERT OR REPLACE INTO novels(novel_id,path,title,status,error) VALUES(?,?,?,?,?)",
                (sha1(path.name)[:16], str(path), path.stem, "error", str(e)[:500]),
            )
            db.commit()
        stats[r] = stats.get(r, 0) + 1
    print(f"\n完成: {json.dumps(stats, ensure_ascii=False)}")
    print(f"向量库位置: {settings.chroma_dir}")


if __name__ == "__main__":
    main()
