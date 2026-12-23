import itertools
import math
import re
import threading
from collections import defaultdict
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.config import Settings
from app.schemas import Chunk, Hit
from app.storage import Store

DEMO_STOPWORDS = {
    "是否", "可以", "能够", "需要", "哪些", "什么", "如何", "怎么", "多少",
    "有没有", "相关", "规定", "情况", "问题", "要求", "说明", "办法", "规则",
}

DEMO_GENERIC_TERMS = {"材料", "要求", "规定", "办法", "规则", "情况"}


def tokens(text: str) -> list[str]:
    """中文双字词 + 英文/数字，保留条款标识，减少单字常用词造成的误召回。"""
    text = re.sub(r"\s+", "", text.lower())
    words = []
    for part in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text):
        if re.fullmatch(r"[\u4e00-\u9fff]+", part):
            # 使用滑动双字词，避免“第二条差旅报销”这类边界导致词语错位。
            words.extend(part[index:index + 2] for index in range(len(part) - 1))
        else:
            words.append(part)
    words += re.findall(r"第[零〇一二三四五六七八九十百千万\d]+条", text)
    return words


def demo_relevance(question: str, text: str) -> float:
    """为演示模式计算轻量相关性，兼顾词覆盖和连续短语。"""
    question_tokens = [token for token in tokens(question) if token not in DEMO_STOPWORDS]
    document_tokens = tokens(text)
    query_set = set(question_tokens)
    overlap = query_set & set(document_tokens)
    distinctive_overlap = overlap - DEMO_GENERIC_TERMS

    # 只命中“材料/要求”等泛词时，不能认为找到了答案。
    if not distinctive_overlap:
        return 0.0

    coverage = len(overlap) / max(1, len(query_set))
    phrase_matches = sum(
        1 for left, right in itertools.pairwise(question_tokens)
        if any(
            document_tokens[index] == left and document_tokens[index + 1] == right
            for index in range(len(document_tokens) - 1)
        )
    )
    phrase_bonus = 0.35 * phrase_matches / max(1, len(question_tokens) - 1)
    return min(1.0, coverage + phrase_bonus)


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    """使用 Reciprocal Rank Fusion 合并多个候选 ID 排名。

    Args:
        rankings: 各检索器按相关性从高到低排列的候选 ID 列表。
        k: RRF 平滑常数，用于控制高排名位置的分数差异。

    Returns:
        按融合分数从高到低排列的去重候选 ID 列表。
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            scores[item] += 1 / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


@dataclass
class _BM25Index:
    chunks: list[Chunk]
    by_id: dict[str, Chunk]
    bm25: BM25Okapi


class Retriever:
    def __init__(self, settings: Settings, store: Store):
        """初始化检索器，并在真实模式加载模型、向量库及已有索引。

        Args:
            settings: 应用配置，包含模型名称、数据目录和检索数量。
            store: 保存规范文本块的持久化存储。
        """
        self.settings, self.store = settings, store
        self._lock = threading.RLock()
        self._bm25_cache: dict[str | None, _BM25Index] = {}
        self.encoder = self.reranker = self.collection = None
        if settings.app_mode == "real":
            import chromadb
            from sentence_transformers import CrossEncoder, SentenceTransformer
            self.encoder = SentenceTransformer(settings.embedding_model)
            self.reranker = CrossEncoder(settings.reranker_model)
            self.collection = chromadb.PersistentClient(
                path=str(settings.data_dir / "chroma")
            ).get_or_create_collection("regulations")
            self.index(store.chunks())

    def invalidate_cache(self, doc_ids: set[str] | None = None) -> None:
        """使内存中的 BM25 索引缓存失效，供下次检索按需重建。"""
        with self._lock:
            if doc_ids is None:
                self._bm25_cache.clear()
                return
            self._bm25_cache.pop(None, None)
            for doc_id in doc_ids:
                self._bm25_cache.pop(doc_id, None)

    def _get_bm25_index(self, doc_id: str | None) -> _BM25Index | None:
        """获取或构建指定范围（全量或单文档）的内存 BM25 索引。"""
        with self._lock:
            cached = self._bm25_cache.get(doc_id)
            if cached is not None:
                return cached
            chunks = self.store.chunks(doc_id)
            if not chunks:
                return None
            corpus = [tokens(c.text) or ["_"] for c in chunks]
            index = _BM25Index(
                chunks=chunks,
                by_id={c.chunk_id: c for c in chunks},
                bm25=BM25Okapi(corpus),
            )
            self._bm25_cache[doc_id] = index
            return index

    def index(self, chunks: list[Chunk]):
        """将文本块编码为向量并写入 Chroma 向量集合，同时失效 BM25 缓存。

        Args:
            chunks: 需要新增或更新向量索引的文本块。

        Returns:
            None。若输入为空，则不执行写入。
        """
        if not chunks:
            return
        doc_ids = {c.doc_id for c in chunks}
        try:
            if self.collection is None:
                return
            with self._lock:
                # 小批量避免超出 Chroma 单次写入限制。
                for start in range(0, len(chunks), 64):
                    batch = chunks[start:start + 64]
                    vectors = self.encoder.encode([c.text for c in batch], normalize_embeddings=True)
                    self.collection.upsert(
                        ids=[c.chunk_id for c in batch], embeddings=vectors.tolist(),
                        documents=[c.text for c in batch],
                        metadatas=[{"doc_id": c.doc_id} for c in batch],
                    )
        finally:
            self.invalidate_cache(doc_ids)

    def search(self, question: str, doc_id: str | None = None,
               variant: str = "rerank") -> list[Hit]:
        """执行 BM25/向量召回、排名融合及可选重排。

        Args:
            question: 用户问题或改写后的检索查询。
            doc_id: 可选的文档 ID；提供时只检索该文档的片段。
            variant: 检索方案；``vector`` 仅用向量结果，``rerank`` 使用融合并在真实模式重排。

        Returns:
            按最终相关性排序、最多包含 ``top_n`` 个结果的命中列表。
        """
        index = self._get_bm25_index(doc_id)
        if index is None:
            return []
        chunks, by_id = index.chunks, index.by_id
        query = tokens(question)
        with self._lock:
            scores = index.bm25.get_scores(query)
        lexical = [chunks[i].chunk_id for i in sorted(
            range(len(chunks)), key=lambda i: scores[i], reverse=True
        )[:self.settings.recall_k]]
        if self.collection is not None:
            vector = self.encoder.encode(["为这个句子生成表示以用于检索相关文章：" + question],
                                         normalize_embeddings=True).tolist()
            with self._lock:
                result = self.collection.query(
                    query_embeddings=vector, n_results=min(self.settings.recall_k, len(chunks)),
                    **({"where": {"doc_id": doc_id}} if doc_id else {}),
                )
            semantic = [cid for cid in result["ids"][0] if cid in by_id]
        else:
            if variant != "rerank":
                raise ValueError("demo 模式不支持真实向量/混合检索对比")
            semantic = []
        candidates = semantic if variant == "vector" else rrf([semantic, lexical])
        candidates = candidates[:self.settings.recall_k]
        if not candidates:
            return []
        if self.reranker is not None and variant == "rerank":
            logits = self.reranker.predict([(question, by_id[cid].text) for cid in candidates])
            relevance = [1 / (1 + math.exp(-max(-60, min(60, float(s))))) for s in logits]
        else:
            relevance = [demo_relevance(question, by_id[cid].text) for cid in candidates]
        hits = [Hit(chunk=by_id[cid], score=score) for cid, score in zip(candidates, relevance)]
        if variant == "rerank":
            hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:self.settings.top_n]
