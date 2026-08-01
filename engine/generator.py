"""生成引擎：灵感 → 大纲(DeepSeek) → 风格检索 → 逐段扩写 → 去重回路 → 成稿。

三种文风来源：
    1. 指定库内作者/作品名 → 检索该作者的真实段落做范文
    2. 描述文风（如"像张爱玲那样苍凉细腻"）→ 语义检索最接近的库内段落
    3. 不指定 → 由灵感内容自动匹配
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import AsyncIterator, Callable, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from common import STYLE_COLL, embed, get_collection
from config import settings
from dedup.checker import Verdict, check_plot, check_prose

# ---------------------------------------------------------------- DeepSeek 客户端


class LLM:
    def __init__(self):
        self.client = httpx.AsyncClient(
            base_url=settings.deepseek_base_url,
            headers={"Authorization": f"Bearer {settings.deepseek_api_key}"},
            timeout=settings.request_timeout,
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=20))
    async def chat(self, model: str, messages: list[dict],
                   temperature: float = 0.8, json_mode: bool = False) -> str:
        body = {"model": model, "messages": messages, "temperature": temperature}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        r = await self.client.post("/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    async def close(self):
        await self.client.aclose()


def _extract_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"未找到 JSON: {text[:200]}")
    return json.loads(m.group())


# ---------------------------------------------------------------- 风格检索


def retrieve_style_refs(style_hint: str, inspiration: str, k: Optional[int] = None) -> list[dict]:
    """检索风格范文段落。优先按作者/书名过滤，否则语义匹配。"""
    k = k or settings.style_ref_count
    coll = get_collection(STYLE_COLL)
    if coll.count() == 0:
        return []

    where = None
    hint = (style_hint or "").strip()
    if hint:
        # 尝试精确匹配作者名或书名
        for field in ("author", "title"):
            probe = coll.get(where={field: hint}, limit=1)
            if probe.get("ids"):
                where = {field: hint}
                break

    query_text = hint if hint else inspiration
    res = coll.query(
        query_embeddings=embed([query_text], is_query=True),
        n_results=min(k * 3, coll.count()),
        where=where,
        include=["documents", "metadatas"],
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]

    # 多样性：同一部作品最多取 2 段
    refs, seen = [], {}
    for doc, meta in zip(docs, metas):
        nid = meta.get("novel_id", "?")
        if seen.get(nid, 0) >= 2:
            continue
        seen[nid] = seen.get(nid, 0) + 1
        refs.append({"text": doc, "title": meta.get("title", "?"),
                     "author": meta.get("author", ""), "pacing": meta.get("pacing", "")})
        if len(refs) >= k:
            break
    return refs


def style_brief(refs: list[dict]) -> str:
    if not refs:
        return "（库中暂无范文，按你对该文风的理解执行）"
    parts = []
    for i, r in enumerate(refs, 1):
        parts.append(f"【范文{i}】出自《{r['title']}》：\n{r['text'][:600]}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- 大纲

OUTLINE_SYSTEM = """你是一位资深小说编辑，擅长把一个模糊的灵感发展成结构完整、有原创性的短篇小说大纲。
严格输出 JSON，不要输出任何其他文字。"""

OUTLINE_PROMPT = """核心灵感：{inspiration}
目标文风参考：{style_hint}
目标总字数：约 {target_chars} 字

要求：
1. 基于灵感发展出原创情节，禁止套用任何知名作品的标志性桥段
2. 结构：触发事件 → 2-4 个递进冲突 → 高潮 → 余波
3. 每个情节段给出：概要(summary，50字内)、该段目标字数(chars)、情绪基调(mood)
4. 输出格式：
{{
  "title": "小说标题",
  "logline": "一句话故事梗概",
  "plot_points": ["情节点1", "情节点2", ...],   // 8-14 个短句，描述关键事件链
  "sections": [
    {{"summary": "...", "chars": 800, "mood": "..."}},
    ...
  ]
}}"""


async def gen_outline(llm: LLM, inspiration: str, style_hint: str,
                      target_chars: int, avoid: str = "") -> dict:
    prompt = OUTLINE_PROMPT.format(
        inspiration=inspiration, style_hint=style_hint or "不限", target_chars=target_chars
    )
    if avoid:
        prompt += f"\n\n特别注意：上一版大纲因下述原因被判定与已有作品撞车，必须换一条完全不同的情节路线：\n{avoid}"
    raw = await llm.chat(settings.model_outline,
                         [{"role": "system", "content": OUTLINE_SYSTEM},
                          {"role": "user", "content": prompt}],
                         temperature=1.0)
    return _extract_json(raw)


# ---------------------------------------------------------------- 扩写

PROSE_SYSTEM = """你是一位小说家。你的任务是"用指定文风写作"——不是复述范文内容，而是吸收范文的：
句式节奏、用词质感、意象习惯、对话密度、叙事视角的处理方式。
铁律：
1. 绝对禁止照抄范文中任何连续 10 字以上的原文
2. 只写正文，不写标题、不写解释、不加小节编号
3. 与前文自然衔接，人称与时态保持一致"""

PROSE_PROMPT = """{style_block}

--- 任务 ---
小说标题：{title}
整体梗概：{logline}
前文结尾（衔接用）：{prev_tail}

现在请写这一段：
概要：{summary}
情绪基调：{mood}
目标字数：{chars} 字左右
{avoid_block}"""


async def gen_section(llm: LLM, outline: dict, section: dict, prev_tail: str,
                      refs: list[dict], avoid: str = "") -> str:
    model = settings.model_prose
    prompt = PROSE_PROMPT.format(
        style_block="--- 文风范文（学写法，禁抄内容）---\n" + style_brief(refs),
        title=outline.get("title", ""),
        logline=outline.get("logline", ""),
        prev_tail=prev_tail[-200:] if prev_tail else "（这是开头）",
        summary=section.get("summary", ""),
        mood=section.get("mood", ""),
        chars=section.get("chars", 800),
        avoid_block=f"\n上一版因「{avoid}」被去重系统拦截，请彻底换一种写法重写。" if avoid else "",
    )
    return await llm.chat(model, [{"role": "system", "content": PROSE_SYSTEM},
                                  {"role": "user", "content": prompt}], temperature=0.9)


# ---------------------------------------------------------------- 总流水线


async def generate_novel(
    inspiration: str,
    style_hint: str = "",
    target_chars: int = 6000,
    on_event: Optional[Callable[[dict], None]] = None,
) -> dict:
    """完整流水线。on_event 用于向前端推送进度。"""

    def emit(etype: str, **kw):
        if on_event:
            on_event({"type": etype, **kw})

    llm = LLM()
    try:
        # ---- 1. 大纲（含情节去重回路）----
        emit("stage", name="outline", msg="正在生成情节大纲…")
        outline, plot_verdict = None, None
        avoid = ""
        for attempt in range(settings.dedup_max_retry):
            outline = await gen_outline(llm, inspiration, style_hint, target_chars, avoid)
            plot_verdict = check_plot(outline.get("plot_points", []))
            emit("outline", outline=outline, dedup=plot_verdict.dict(), attempt=attempt + 1)
            if plot_verdict.passed:
                break
            avoid = f"{plot_verdict.reason}；撞车对象：{plot_verdict.source}"
            emit("stage", name="outline_retry", msg=f"情节撞车，重新构思（第{attempt + 2}次）…")
        if outline is None:
            raise RuntimeError("大纲生成失败")

        # ---- 2. 风格范文检索 ----
        emit("stage", name="style", msg="正在检索文风范文…")
        refs = retrieve_style_refs(style_hint, inspiration)
        emit("style_refs", refs=[{"title": r["title"], "author": r["author"],
                                  "preview": r["text"][:80]} for r in refs])

        # ---- 3. 逐段扩写 + 去重回路 ----
        sections = outline.get("sections", [])
        prose_parts: list[str] = []
        verdicts: list[dict] = []
        prev_tail = ""
        for idx, sec in enumerate(sections):
            emit("stage", name="prose", msg=f"正在写第 {idx + 1}/{len(sections)} 段…")
            text, verdict = "", None
            avoid = ""
            for attempt in range(settings.dedup_max_retry):
                text = await gen_section(llm, outline, sec, prev_tail, refs, avoid)
                verdict = await asyncio.to_thread(check_prose, text)
                if verdict.passed:
                    break
                avoid = f"{verdict.reason}（来源 {verdict.source}）"
                emit("stage", name="prose_retry",
                     msg=f"第 {idx + 1} 段被去重拦截，重写中（第{attempt + 2}次）…")
            prose_parts.append(text)
            prev_tail = text
            v = verdict.dict() if verdict else {}
            v["section"] = idx
            verdicts.append(v)
            emit("section", index=idx, text=text, dedup=v)

        full = "\n\n".join(prose_parts)
        result = {
            "title": outline.get("title", "无题"),
            "logline": outline.get("logline", ""),
            "outline": outline,
            "content": full,
            "chars": len(full),
            "style_refs": [{"title": r["title"], "author": r["author"]} for r in refs],
            "dedup": {"plot": plot_verdict.dict() if plot_verdict else {}, "sections": verdicts},
        }
        emit("done", result=result)
        return result
    finally:
        await llm.close()


if __name__ == "__main__":
    async def _demo():
        r = await generate_novel("记忆可以被交易", "", 3000,
                                 on_event=lambda e: print(e.get("type"), e.get("msg", "")))
        print(r["title"], r["chars"])

    asyncio.run(_demo())
