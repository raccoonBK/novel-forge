"""三层去重系统。

层1 ���量相似度   —— 生成段落 vs 全库风格样本段落，过高则判定"撞脸"
层2 情节序列匹配 —— 大纲情节点 vs 全库情节点，连续 N 点撞车则判定"套路重合"
层3 原文 n-gram  —— 生成文本 vs 最相似的原文段落，连续 13 字重合即判定"抄写"

设计要点：层3 只对层1 检索回来的候选原文做精确比对，避免为一万篇小说
维护一个巨大的 n-gram 倒排表，内存和磁盘都吃得消。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from common import PLOT_COLL, STYLE_COLL, embed, get_collection, ngrams
from config import settings


@dataclass
class Verdict:
    passed: bool
    layer: str = ""                     # 触发的层：vector / plot / ngram
    score: float = 0.0
    reason: str = ""
    evidence: str = ""                  # 撞车的原文片段
    source: str = ""                    # 来源作品
    details: dict = field(default_factory=dict)

    def dict(self) -> dict:
        return asdict(self)


PASS = Verdict(passed=True, reason="通过")


# ---------------------------------------------------------------- 层1 + 层3

def check_prose(text: str, top_k: int = 6) -> Verdict:
    """对一段生成的正文做层1（向量）+ 层3（n-gram）联合检测。"""
    text = (text or "").strip()
    if len(text) < 60:
        return Verdict(passed=True, reason="文本过短，跳过检测")

    coll = get_collection(STYLE_COLL)
    if coll.count() == 0:
        return Verdict(passed=True, reason="向量库为空，跳过检测")

    res = coll.query(
        query_embeddings=embed([text], is_query=True),
        n_results=min(top_k, coll.count()),
        include=["documents", "metadatas", "distances"],
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    # --- 层3：精确 n-gram 重合（优先级更高，因为是硬证据）---
    gen_grams = ngrams(text, settings.dedup_ngram_n)
    if gen_grams:
        for doc, meta in zip(docs, metas):
            hit = gen_grams & ngrams(doc, settings.dedup_ngram_n)
            if hit:
                frag = max(hit, key=len)
                return Verdict(
                    passed=False, layer="ngram", score=1.0,
                    reason=f"与原文出现连续 {settings.dedup_ngram_n} 字以上重合",
                    evidence=frag,
                    source=f"《{meta.get('title', '?')}》{meta.get('author', '')}",
                    details={"hit_count": len(hit)},
                )

    # --- 层1：语义相似度 ---
    if dists:
        sim = 1.0 - float(dists[0])   # cosine distance → similarity
        if sim > settings.dedup_vector_threshold:
            meta = metas[0] if metas else {}
            return Verdict(
                passed=False, layer="vector", score=round(sim, 4),
                reason=f"语义与已有作品高度重合（相似度 {sim:.3f} > {settings.dedup_vector_threshold}）",
                evidence=(docs[0][:120] + "…") if docs else "",
                source=f"《{meta.get('title', '?')}》{meta.get('author', '')}",
            )
        return Verdict(passed=True, score=round(sim, 4), reason=f"最高相似度 {sim:.3f}，安全")

    return PASS


# ---------------------------------------------------------------- 层2

def check_plot(points: list[str]) -> Verdict:
    """情节点序列去重：逐点检索最相似的已有情节点，
    若连续 N 个点都来自同一部作品且相似度超阈值，判定套路重合。"""
    points = [p for p in (points or []) if p and len(p) >= 6]
    if len(points) < settings.dedup_plot_run_length:
        return Verdict(passed=True, reason="情节点太少，跳过检测")

    coll = get_collection(PLOT_COLL)
    if coll.count() == 0:
        return Verdict(passed=True, reason="情节库为空，跳过检测")

    res = coll.query(
        query_embeddings=embed(points, is_query=True),
        n_results=min(3, coll.count()),
        include=["documents", "metadatas", "distances"],
    )
    all_metas = res.get("metadatas", [])
    all_dists = res.get("distances", [])
    all_docs = res.get("documents", [])

    run_novel, run_len, run_start, best = None, 0, 0, 0.0
    max_sim_overall = 0.0
    for i in range(len(points)):
        metas = all_metas[i] if i < len(all_metas) else []
        dists = all_dists[i] if i < len(all_dists) else []
        if not dists:
            run_novel, run_len = None, 0
            continue
        sim = 1.0 - float(dists[0])
        max_sim_overall = max(max_sim_overall, sim)
        nid = (metas[0] or {}).get("novel_id") if metas else None
        if sim > settings.dedup_plot_threshold and nid:
            if nid == run_novel:
                run_len += 1
            else:
                run_novel, run_len, run_start = nid, 1, i
            best = max(best, sim)
            if run_len >= settings.dedup_plot_run_length:
                title = (metas[0] or {}).get("title", "?")
                sample = all_docs[i][0] if i < len(all_docs) and all_docs[i] else ""
                return Verdict(
                    passed=False, layer="plot", score=round(best, 4),
                    reason=(f"第 {run_start + 1}-{i + 1} 个情节点连续与同一作品重合"
                            f"（{run_len} 连击，相似度 {best:.3f}）"),
                    evidence=sample[:120],
                    source=f"《{title}》",
                    details={"run_length": run_len, "start_index": run_start},
                )
        else:
            run_novel, run_len = None, 0

    return Verdict(passed=True, score=round(max_sim_overall, 4),
                   reason=f"情节最高相似度 {max_sim_overall:.3f}，无连续撞车")


# ---------------------------------------------------------------- 报告

def report(verdicts: list[tuple[str, Verdict]]) -> dict:
    failed = [(k, v) for k, v in verdicts if not v.passed]
    return {
        "passed": not failed,
        "total": len(verdicts),
        "failed_count": len(failed),
        "items": [{"key": k, **v.dict()} for k, v in verdicts],
    }


if __name__ == "__main__":
    demo = "雨把霓虹灯浇成模糊的血块，他推门进去，吧台后的男人没抬头。"
    print(check_prose(demo).dict())
    print(check_plot(["他发现了一个秘密", "对手威胁他", "他决定反击"]).dict())
