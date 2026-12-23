import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.generation import Generator
from app.ingestion import split_document
from app.retrieval import Retriever
from app.schemas import ChatRequest, Feedback
from app.storage import Store

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    lock = threading.RLock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = Store(settings.data_dir)
        retriever = await run_in_threadpool(Retriever, settings, store)
        app.state.store, app.state.retriever = store, retriever
        app.state.generator = Generator(settings, retriever)
        try:
            yield
        finally:
            app.state.generator.close()

    app = FastAPI(title="LexTrace 可溯源知识库问答", version="0.1.0", lifespan=lifespan)
    router = APIRouter()

    @router.get("/health")
    def health():
        return {"status": "ok", "mode": settings.app_mode}

    @router.get("/documents")
    def documents():
        return app.state.store.documents()

    @router.post("/documents", status_code=201)
    async def upload(file: Annotated[UploadFile, File()], effective_date: Annotated[str, Form()] = ""):
        try:
            content = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        finally:
            await file.close()
        if len(content) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, "文件超出上传限制")
        if len(effective_date) > 32:
            raise HTTPException(422, "日期过长")
        name = Path(file.filename or "document.txt").name
        try:
            chunks = await run_in_threadpool(split_document, name, content, effective_date)
        except Exception as exc:
            raise HTTPException(422, "文档解析失败，请检查格式、编码或是否需要 OCR") from exc

        def ingest():
            # SQLite 作为元数据唯一来源先落盘；向量索引失败时重启或重试可从 SQLite 重建。
            with lock:
                app.state.store.upsert(chunks)
                app.state.retriever.index(chunks)
        try:
            await run_in_threadpool(ingest)
        except Exception as exc:
            logger.exception("入库失败")
            raise HTTPException(503, "索引服务暂时不可用，文档未完成入库") from exc
        return {"doc_id": chunks[0].doc_id, "name": name, "chunk_count": len(chunks)}

    @router.get("/documents/{doc_id}")
    def document(doc_id: str):
        chunks = app.state.store.chunks(doc_id)
        if not chunks:
            raise HTTPException(404, "文档不存在")
        return {"doc_id": doc_id, "chunks": chunks}

    @router.get("/chunks/{chunk_id}")
    def chunk(chunk_id: str):
        result = app.state.store.get(chunk_id)
        if result is None:
            raise HTTPException(404, "片段不存在")
        return result

    @router.post("/feedback", status_code=201)
    def feedback(body: Feedback):
        app.state.store.feedback(body)
        return {"saved": True}

    @router.post("/chat")
    async def chat(body: ChatRequest):
        def event(name: str, payload):
            return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        def generate():
            start = time.monotonic()
            yield event("status", {"stage": "retrieving", "mode": settings.app_mode})
            # 校验完整结构化结果后再发送，避免无效引用答案提前显示；
            # 不在此处持有全局入库锁，避免 LLM 网络耗时阻塞其他请求。
            result = app.state.generator.answer(body)
            yield event("answer", result.model_dump())
            yield event("done", {"request_id": result.request_id})
            logger.info("chat request_id=%s mode=%s refused=%s latency_ms=%d usage=%s",
                        result.request_id, result.mode, result.refused,
                        (time.monotonic() - start) * 1000, result.usage)

        return StreamingResponse(generate(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.include_router(router)
    # 兼容直接通过 FastAPI 托管 Angular 构建产物时前端发出的 /api/* 请求。
    app.include_router(router, prefix="/api", include_in_schema=False)

    frontend_root = Path(__file__).resolve().parent.parent / "frontend"
    angular_dist = frontend_root / "dist" / "traceable-rag" / "browser"
    frontend = angular_dist if angular_dist.exists() else frontend_root
    if frontend.exists():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")
    return app


app = create_app()
