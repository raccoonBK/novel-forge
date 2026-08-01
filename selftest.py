"""本地自检：不依赖 chromadb / torch，验证纯 Python 核心逻辑正确性。

用法: python3 selftest.py
在没有装重型依赖的机器上也能跑，用于快速确认代码没有语法/逻辑错误。
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))

# ---- 打桩：屏蔽尚未安装的重型依赖 ----
for name in ("chromadb", "sentence_transformers", "chardet", "tqdm"):
    if name not in sys.modules:
        mod = types.ModuleType(name)
        if name == "sentence_transformers":
            mod.SentenceTransformer = lambda *a, **k: None
        if name == "chardet":
            mod.detect = lambda b: {"encoding": "utf-8"}
        if name == "tqdm":
            mod.tqdm = lambda x, **k: x
        sys.modules[name] = mod

try:
    from pydantic_settings import BaseSettings  # noqa: F401
    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False
    # 打桩 config，让 common 能导入
    cfg = types.ModuleType("config")

    class _S:
        chunk_size = 900
        chunk_overlap = 100
        min_novel_chars = 2000
        embed_batch = 64
        embed_model = "BAAI/bge-small-zh-v1.5"
        state_db = ROOT / "data" / "state.sqlite"
        chroma_dir = ROOT / "data" / "chroma"
        novels_dir = ROOT / "data" / "novels"
        work_dir = ROOT / "data" / "work"
        output_dir = ROOT / "data" / "output"
        dedup_vector_threshold = 0.86
        dedup_plot_threshold = 0.80
        dedup_plot_run_length = 3
        dedup_ngram_n = 13
        dedup_max_retry = 3
        style_ref_count = 4

        def ensure_dirs(self):
            for p in (self.novels_dir, self.work_dir, self.chroma_dir, self.output_dir):
                p.mkdir(parents=True, exist_ok=True)

    cfg.settings = _S()
    cfg.settings.ensure_dirs()
    cfg.ROOT = ROOT
    sys.modules["config"] = cfg

from common import chunk_text, cjk_len, clean_text, ngrams, sha1, split_sentences  # noqa: E402
from config import settings  # noqa: E402

PASS, FAIL = [], []


def check(name: str, cond: bool, detail: str = ""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'✓' if cond else '✗'} {name}" + (f"  → {detail}" if detail else ""))


SAMPLE = """第一章　雨夜

请记住本站域名：www.example-novel.com，最新章节无弹窗！

雨把霓虹灯浇成模糊的血块。他推门进去，吧台后的男人没抬头，只把一只缺口的玻璃杯推过来。冰块撞在杯壁上，像某种暗号。

"还是老样子？"男人问。

"嗯。"

他坐下。这家酒吧他来了七年，从没换过位置——最靠里那张，背对着门。不是不想看见谁进来，是不想被谁看见。

外面的雨声忽然大了起来。有人在门口收伞，水珠甩了一地。他没回头，但从玻璃杯的反光里，他看见了那件熟悉的灰色风衣。

本章未完，点击下一页继续阅读

七年了。她终于还是来了。

"我以为你死了。"她在他旁边坐下，声音很轻，像怕惊动什么。

"我也以为。"他说。

酒保识趣地走开了。吧台上只剩两只杯子，一只有缺口，一只是新的。她盯着那个缺口看了很久。

"那件事……"

"别说了。"他打断她，"说了也没用。"

她沉默。雨还在下。霓虹灯把她的侧脸切成一半红一半暗，那道分界线正好落在她的眼睛上。他忽然想起很多年前的一个下午，也是这样的光，也是这样的沉默，只不过那时候他们还年轻，还相信有些事情是可以挽回的。
"""


def main():
    print("\n[1] 文本清洗")
    cleaned = clean_text(SAMPLE)
    check("去除网址广告行", "www.example-novel.com" not in cleaned)
    check("去除'最新章节'水印", "最新章节" not in cleaned)
    check("去除'本章未完'插入语", "本章未完" not in cleaned)
    check("保留正文内容", "霓虹灯浇成模糊的血块" in cleaned)
    check("中文引号已归一", "“" not in cleaned and '"还是老样子？"' in cleaned)
    check("中文字符统计正常", cjk_len(cleaned) > 300, f"{cjk_len(cleaned)} 字")

    print("\n[2] 句子切分")
    sents = split_sentences(cleaned)
    check("切出多个句子", len(sents) > 15, f"{len(sents)} 句")
    check("句子以标点结尾", sum(1 for s in sents if s[-1] in "。！？!?…\"") > len(sents) * 0.6)
    check("无空句", all(s.strip() for s in sents))

    print("\n[3] 分块（不劈断句子）")
    chunks = chunk_text(cleaned, size=200, overlap=40)
    check("产生多个块", len(chunks) >= 2, f"{len(chunks)} 块")
    check("块长度合理", all(80 < len(c) < 600 for c in chunks),
          f"长度 {[len(c) for c in chunks]}")
    joined = "".join(chunks)
    check("内容无丢失（首句保留）", cleaned[:20] in joined)

    print("\n[4] n-gram 去重核心")
    a = "雨把霓虹灯浇成模糊的血块，他推门进去，吧台后的男人没抬头。"
    b = "外面下着雨，霓虹灯的光很暗，他走进酒吧点了杯酒。"
    c = "今天天气不错，阳光明媚，适合出门散步游玩看风景。"
    ga, gb, gc = ngrams(a, 13), ngrams(b, 13), ngrams(c, 13)
    check("自身完全重合", len(ga & ga) > 0)
    check("改写后不误判", len(ga & gb) == 0, f"重合 {len(ga & gb)} 个")
    check("无关文本不重合", len(ga & gc) == 0)
    near_copy = "他推门进去，吧台后的男人没抬头，随手推来一只杯子。"
    hit = ga & ngrams(near_copy, 13)
    check("抄写 13 字以上能抓到", len(hit) > 0, f"命中「{max(hit, key=len) if hit else ''}」")
    check("标点不影响比对", ngrams("你好，世界。测试一下标点符号", 5) ==
          ngrams("你好世界测试一下标点符号", 5))

    print("\n[5] 风格指纹")
    from ingest.pipeline import guess_title_author, plot_points, style_features
    feats = style_features(cleaned)
    check("平均句长合理", 5 < feats["sentence_length_avg"] < 80,
          f"{feats['sentence_length_avg']} 字/句")
    check("对话占比在 0-1", 0 <= feats["dialogue_ratio"] <= 1, f"{feats['dialogue_ratio']}")
    check("识别出对话", feats["dialogue_ratio"] > 0)
    check("节奏判定有效", feats["pacing"] in ("fast", "medium", "slow"), feats["pacing"])
    check("短句率在 0-1", 0 <= feats["short_sentence_ratio"] <= 1)

    print("\n[6] 标题作者解析")
    cases = [
        ("《雨夜》-张三", "雨夜", "张三"),
        ("《长夜行》作者：李四", "长夜行", "李四"),
        ("孤城_王五", "孤城", "王五"),
    ]
    for stem, et, ea in cases:
        t, a_ = guess_title_author(Path(f"{stem}.txt"), "")
        check(f"解析 {stem}", t == et and a_ == ea, f"→ {t} / {a_}")

    print("\n[7] 情节点抽取")
    long_text = cleaned * 6
    pts = plot_points(long_text, n_segments=8)
    check("抽出情节点", len(pts) > 0, f"{len(pts)} 个")
    check("情节点长度合理", all(8 <= len(p) <= 120 for p in pts))
    if pts:
        print(f"      示例: {pts[0][:40]}…")

    print("\n[8] 哈希与状态表")
    check("sha1 稳定", sha1("测试") == sha1("测试"))
    check("sha1 区分不同输入", sha1("测试a") != sha1("测试b"))
    from common import get_db
    db = get_db()
    db.execute("INSERT OR REPLACE INTO novels(novel_id,title,status) VALUES(?,?,?)",
               ("_selftest", "自检", "done"))
    db.commit()
    row = db.execute("SELECT title FROM novels WHERE novel_id='_selftest'").fetchone()
    check("SQLite 读写正常", row and row[0] == "自检")
    db.execute("DELETE FROM novels WHERE novel_id='_selftest'")
    db.commit()

    print("\n[9] 模块语法检查")
    import ast
    for f in ["config.py", "common.py", "ingest/pipeline.py", "dedup/checker.py",
              "engine/generator.py", "app/main.py", "train/build_dataset.py"]:
        p = ROOT / f
        try:
            ast.parse(p.read_text(encoding="utf-8"))
            check(f"{f} 语法正确", True)
        except SyntaxError as e:
            check(f"{f} 语法正确", False, str(e))

    print("\n" + "=" * 58)
    print(f"通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
    if FAIL:
        print("失败项：" + "、".join(FAIL))
        sys.exit(1)
    print("✅ 核心逻辑全部通过。装完依赖即可上线。")


if __name__ == "__main__":
    main()
