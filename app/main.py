"""FastAPI 服务：网页界面 + 流式生成 API。

启动:  uvicorn app.main:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tarfile
import tempfile
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from common import STYLE_COLL, get_collection, get_db
from config import settings
from dedup.checker import check_prose
from engine.generator import LLM, gen_section, generate_novel, retrieve_style_refs

app = FastAPI(title="Novel Forge", version="1.0")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/status")
async def status():
    db = get_db()
    row = db.execute("SELECT COUNT(*), COALESCE(SUM(chars),0) FROM novels WHERE status='done'").fetchone()
    try:
        chunks = get_collection(STYLE_COLL).count()
    except Exception:
        chunks = 0
    return {
        "novels": row[0], "total_chars": row[1], "style_chunks": chunks,
        "api_key_set": bool(settings.deepseek_api_key),
        "thresholds": {
            "vector": settings.dedup_vector_threshold,
            "ngram": settings.dedup_ngram_n,
            "plot_run": settings.dedup_plot_run_length,
        },
    }


@app.get("/api/authors")
async def authors(limit: int = 60):
    db = get_db()
    rows = db.execute(
        "SELECT author, COUNT(*) c FROM novels WHERE status='done' AND author!='未知' "
        "GROUP BY author ORDER BY c DESC LIMIT ?", (limit,)
    ).fetchall()
    return [{"author": r[0], "count": r[1]} for r in rows]


class GenReq(BaseModel):
    inspiration: str
    style_hint: str = ""
    target_chars: int = 6000


@app.post("/api/generate")
async def generate(req: GenReq):
    """SSE 流式返回生成进度。"""
    if not settings.deepseek_api_key:
        raise HTTPException(400, "尚未配置 DEEPSEEK_API_KEY，请在 .env 中填写后重启")
    if not req.inspiration.strip():
        raise HTTPException(400, "灵感不能为空")

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def on_event(ev: dict):
        loop.call_soon_threadsafe(queue.put_nowait, ev)

    async def runner():
        try:
            result = await generate_novel(
                req.inspiration, req.style_hint,
                max(500, min(req.target_chars, 40000)), on_event
            )
            job_id = uuid.uuid4().hex[:12]
            get_db().execute(
                "INSERT OR REPLACE INTO jobs(job_id,payload,status,result) VALUES(?,?,?,?)",
                (job_id, req.model_dump_json(), "done", json.dumps(result, ensure_ascii=False)),
            )
            get_db().commit()
            await queue.put({"type": "saved", "job_id": job_id})
        except Exception as e:  # noqa: BLE001
            await queue.put({"type": "error", "msg": f"{type(e).__name__}: {e}"})
        finally:
            await queue.put({"type": "__end__"})

    asyncio.create_task(runner())

    async def stream():
        while True:
            ev = await queue.get()
            if ev.get("type") == "__end__":
                break
            yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class RewriteReq(BaseModel):
    outline: dict
    section_index: int
    prev_tail: str = ""
    style_hint: str = ""
    inspiration: str = ""


@app.post("/api/rewrite")
async def rewrite(req: RewriteReq):
    """单段重写。"""
    secs = req.outline.get("sections", [])
    if not 0 <= req.section_index < len(secs):
        raise HTTPException(400, "段落索引越界")
    refs = retrieve_style_refs(req.style_hint, req.inspiration)
    llm = LLM()
    try:
        text = await gen_section(llm, req.outline, secs[req.section_index], req.prev_tail, refs)
    finally:
        await llm.close()
    v = await asyncio.to_thread(check_prose, text)
    return {"text": text, "dedup": v.dict()}


class CheckReq(BaseModel):
    text: str


@app.post("/api/check")
async def check(req: CheckReq):
    v = await asyncio.to_thread(check_prose, req.text)
    return v.dict()


class ExportReq(BaseModel):
    title: str
    content: str


@app.post("/api/export")
async def export(req: ExportReq):
    safe = "".join(c for c in req.title if c.isalnum() or c in " 　-_（）()")[:40] or "无题"
    fn = f"{safe}_{datetime.now():%Y%m%d_%H%M%S}.md"
    path = settings.output_dir / fn
    path.write_text(f"# {req.title}\n\n{req.content}\n", encoding="utf-8")
    return FileResponse(path, filename=fn, media_type="text/markdown")


# ---------------------------------------------------------------- 小说上传 + 入库

_ingest_progress = {"running": False, "done": 0, "total": 0, "status": "idle"}


@app.post("/api/upload")
async def upload_novels(file: UploadFile = File(...)):
    """上传小说压缩包（zip / tar.gz），解压到 data/novels。"""
    fn = file.filename or "novels.zip"
    suffix = Path(fn).suffix.lower()
    ext = fn.lower().rsplit(".", 1)[-1] if "." in fn else ""
    is_tar = suffix == ".gz" or suffix == ".tgz" or ext in ("tgz", "tar.gz")

    if not (suffix == ".zip" or is_tar):
        raise HTTPException(400, "仅支持 .zip 或 .tar.gz")

    settings.novels_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(await file.read())
        tmp.flush()
        tmp_path = tmp.name

    try:
        count = 0
        if is_tar:
            with tarfile.open(tmp_path, "r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if not name:
                        continue
                    target = settings.novels_dir / name
                    if not target.exists():
                        with tf.extractfile(member) as src:
                            if src:
                                target.write_bytes(src.read())
                        count += 1
        else:
            with zipfile.ZipFile(tmp_path) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = Path(info.filename).name
                    if not name:
                        continue
                    target = settings.novels_dir / name
                    if not target.exists():
                        target.write_bytes(zf.read(info))
                        count += 1
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    # 列出支持的文件
    real = sum(1 for _ in settings.novels_dir.rglob("*.txt"))
    return {"uploaded": count, "total_novels_ready": real, "novels_dir": str(settings.novels_dir)}


@app.post("/api/ingest")
async def start_ingest(limit: int = 0):
    """触发后台入库。返回后可用 /api/ingest/status 查进度。"""
    if _ingest_progress["running"]:
        return {"error": "入库已在运行中", **_ingest_progress}

    def _run():
        from ingest.pipeline import process_one, SUPPORTED
        from common import get_db

        db = get_db()
        files = sorted(p for p in settings.novels_dir.rglob("*") if p.suffix.lower() in SUPPORTED)
        if limit:
            files = files[:limit]
        _ingest_progress["total"] = len(files)
        _ingest_progress["done"] = 0
        _ingest_progress["running"] = True
        _ingest_progress["status"] = "processing"
        for path in files:
            try:
                process_one(path, db)
            except Exception as e:  # noqa: BLE001
                pass
            _ingest_progress["done"] += 1
        _ingest_progress["running"] = False
        _ingest_progress["status"] = "done"

    threading.Thread(target=_run, daemon=True).start()
    return {"message": "入库已启动", "limit": limit, "total": _ingest_progress["total"]}


@app.get("/api/ingest/status")
async def ingest_status():
    return _ingest_progress
