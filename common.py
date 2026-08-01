"""共享工具：向量模型单例、Chroma 客户端、文本工具、SQLite 状态表。"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
from functools import lru_cache
from typing import Iterable, Sequence

from config import settings

# ---------------------------------------------------------------- 文本工具

CJK = r"\u4e00-\u9fff"
SENT_END = "。！？!?…"
_ws_re = re.compile(r"[ \t\u3000]+")
_blank_re = re.compile(r"\n{3,}")
# 常见广告/水印行
_junk_re = re.compile(
    r"(本章未完|点击下一页|请记住本站|www\.|http[s]?://|最新章节|无弹窗|"
    r"手机阅读|txt下载|免费阅读|加入书签|投推荐票|求月票|求订阅|@\w+)",
    re.IGNORECASE,
)


def clean_text(raw: str) -> str:
    """去广告行、归一空白、统一标点。"""
    lines = []
    for line in raw.splitlines():
        line = _ws_re.sub(" ", line).strip()
        if not line:
            lines.append("")
            continue
        if _junk_re.search(line):
            continue
        # 纯符号或超短噪声行
        if len(line) <= 2 and not re.search(f"[{CJK}]", line):
            continue
        lines.append(line)
    text = "\n".join(lines)
    text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    text = _blank_re.sub("\n\n", text)
    return text.strip()


def cjk_len(text: str) -> int:
    return len(re.findall(f"[{CJK}]", text))


def split_sentences(text: str) -> list[str]:
    out, buf = [], []
    for ch in text:
        buf.append(ch)
        if ch in SENT_END:
            s = "".join(buf).strip()
            if s:
                out.append(s)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """按句子边界聚合成块，避免把句子劈断。"""
    size = size or settings.chunk_size
    overlap = overlap if overlap is not None else settings.chunk_overlap
    sents = split_sentences(text)
    chunks, buf, cur = [], [], 0
    for s in sents:
        buf.append(s)
        cur += len(s)
        if cur >= size:
            chunks.append("".join(buf))
            if overlap > 0:
                keep, back = [], 0
                for s2 in reversed(buf):
                    keep.insert(0, s2)
                    back += len(s2)
                    if back >= overlap:
                        break
                buf, cur = keep, back
            else:
                buf, cur = [], 0
    if cur >= size * 0.35 and buf:
        chunks.append("".join(buf))
    return chunks


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


def ngrams(text: str, n: int) -> set[str]:
    """仅保留中文与字母数字后取 n-gram，避免标点干扰比对。"""
    s = re.sub(rf"[^{CJK}a-zA-Z0-9]", "", text)
    if len(s) < n:
        return set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


# ---------------------------------------------------------------- 向量模型

_embed_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model)


def embed(texts: Sequence[str], is_query: bool = False) -> list[list[float]]:
    if not texts:
        return []
    model = get_embedder()
    payload = [f"为这个句子生成表示以用于检索相关文章：{t}" if is_query else t for t in texts]
    with _embed_lock:
        vecs = model.encode(
            payload,
            batch_size=settings.embed_batch,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    return [v.tolist() for v in vecs]


# ---------------------------------------------------------------- Chroma

STYLE_COLL = "style_chunks"   # 风格样本段落
PLOT_COLL = "plot_points"     # 情节点


@lru_cache(maxsize=1)
def get_chroma():
    import chromadb

    return chromadb.PersistentClient(path=str(settings.chroma_dir))


def get_collection(name: str):
    return get_chroma().get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )


# ---------------------------------------------------------------- 状态表

_SCHEMA = """
CREATE TABLE IF NOT EXISTS novels (
    novel_id   TEXT PRIMARY KEY,
    path       TEXT,
    title      TEXT,
    author     TEXT,
    chars      INTEGER,
    status     TEXT,
    error      TEXT,
    features   TEXT,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS ngram_index (
    gram     TEXT,
    novel_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_gram ON ngram_index(gram);
CREATE TABLE IF NOT EXISTS jobs (
    job_id     TEXT PRIMARY KEY,
    payload    TEXT,
    status     TEXT,
    result     TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


def get_db() -> sqlite3.Connection:
    settings.state_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.state_db, timeout=60, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn
