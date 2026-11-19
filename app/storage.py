"""SQLite 是元数据唯一来源；Chroma、BM25 为可重建索引。"""
import json
import sqlite3
from pathlib import Path

from app.schemas import Chunk, Feedback


class Store:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "metadata.sqlite3"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, doc_id TEXT, payload TEXT);
                CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
                CREATE TABLE IF NOT EXISTS feedback(
                    id INTEGER PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP, payload TEXT
                );
            """)

    def connect(self):
        return sqlite3.connect(self.path)

    def upsert(self, chunks: list[Chunk]):
        with self.connect() as db:
            db.executemany("INSERT OR REPLACE INTO chunks VALUES (?, ?, ?)",
                           [(c.chunk_id, c.doc_id, c.model_dump_json()) for c in chunks])

    def chunks(self, doc_id: str | None = None) -> list[Chunk]:
        with self.connect() as db:
            if doc_id:
                rows = db.execute("SELECT payload FROM chunks WHERE doc_id=? ORDER BY id", (doc_id,))
            else:
                rows = db.execute("SELECT payload FROM chunks ORDER BY id")
            return [Chunk.model_validate_json(row[0]) for row in rows]

    def get(self, chunk_id: str) -> Chunk | None:
        with self.connect() as db:
            row = db.execute("SELECT payload FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        return Chunk.model_validate_json(row[0]) if row else None

    def documents(self):
        documents = {}
        for chunk in self.chunks():
            item = documents.setdefault(chunk.doc_id, {
                "doc_id": chunk.doc_id, "name": chunk.document_name,
                "effective_date": chunk.effective_date, "chunk_count": 0,
            })
            item["chunk_count"] += 1
        return list(documents.values())

    def feedback(self, feedback: Feedback):
        with self.connect() as db:
            db.execute("INSERT INTO feedback(payload) VALUES (?)", (json.dumps(feedback.model_dump()),))
