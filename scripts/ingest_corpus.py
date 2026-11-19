"""将 data/corpus/txt 下的已下载语料批量写入当前知识库。"""
from pathlib import Path

from app.config import Settings
from app.ingestion import split_document
from app.retrieval import Retriever
from app.storage import Store


def main():
    root = Path(__file__).resolve().parents[1]
    settings = Settings()
    store = Store(settings.data_dir)
    retriever = Retriever(settings, store)
    files = sorted((root / "data" / "corpus" / "txt").glob("*.txt"))
    if not files:
        raise SystemExit("没有找到语料，请先运行 python scripts/download_corpus.py")
    total = 0
    for path in files:
        chunks = split_document(path.name, path.read_bytes())
        store.upsert(chunks)
        retriever.index(chunks)
        total += len(chunks)
        print(f"{path.name}: {len(chunks)} chunks")
    print(f"ingested {len(files)} documents, {total} chunks into {settings.data_dir}")


if __name__ == "__main__":
    main()
