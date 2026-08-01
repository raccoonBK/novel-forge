"""全局配置。所有可调参数集中在此，部署时改 .env 即可，不用碰代码。"""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).parent.resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # ---------- DeepSeek ----------
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    model_outline: str = "deepseek-reasoner"   # 大纲用推理模型，结构更稳
    model_prose: str = "deepseek-chat"         # 扩写用对话模型，更快更便宜

    # ---------- 本地微调模型（可选，第二阶段启用）----------
    local_model_enabled: bool = False
    local_model_url: str = "http://127.0.0.1:8000/v1"
    local_model_name: str = "qwen2.5-7b-style-lora"

    # ---------- 路径（优先环境变量，适配容器/CFS 挂载）----------
    _data_root: Path = Path("/data")
    novels_dir: Path = _data_root / "novels"
    work_dir: Path = _data_root / "work"
    chroma_dir: Path = _data_root / "chroma"
    output_dir: Path = _data_root / "output"
    state_db: Path = _data_root / "state.sqlite"

    # ---------- 向量模型 ----------
    embed_model: str = "BAAI/bge-small-zh-v1.5"      # 中文小模型，CPU 也能跑
    embed_batch: int = 64

    # ---------- 切分 ----------
    chunk_size: int = 900          # 每个风格样本块的目标字数
    chunk_overlap: int = 100
    min_novel_chars: int = 2000    # 低于此字数视为无效文件

    # ---------- 去重阈值 ----------
    dedup_vector_threshold: float = 0.86     # 层1：段落向量相似度上限
    dedup_plot_threshold: float = 0.80       # 层2：情节点语义相似度上限
    dedup_plot_run_length: int = 3           # 层2：连续 N 个情节点撞车即判失败
    dedup_ngram_n: int = 13                  # 层3：连续 N 字原文重合即判失败
    dedup_max_retry: int = 3                 # 单段最多重写次数

    # ---------- 生成 ----------
    style_ref_count: int = 4       # 每次扩写检索几个风格范例段落
    max_concurrency: int = 4       # 并发扩写段落数
    request_timeout: int = 300

    def ensure_dirs(self) -> None:
        for p in (self.novels_dir, self.work_dir, self.chroma_dir, self.output_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
