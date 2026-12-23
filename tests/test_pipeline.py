from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.generation import Generator
from app.ingestion import split_document
from app.main import create_app
from app.retrieval import Retriever, rrf
from app.schemas import ChatRequest, Hit, ModelAnswer
from app.storage import Store


def settings(tmp_path):
    return Settings(_env_file=None, data_dir=tmp_path, app_mode="demo")


def test_chunk_boundaries_and_overlap():
    chunks = split_document("制度.md", ("第一章 费用\n第一条 " + "甲" * 900 + "\n第二条 报销期限十天").encode())
    first = [c for c in chunks if c.clause == "第一条"]
    assert all(len(c.text) <= 450 for c in chunks)
    assert first[0].text[-60:] == first[1].text[:60]
    assert first[-1].text.endswith("甲")
    assert chunks[-1].clause == "第二条"
    assert chunks[-1].chapter == "第一章 费用"


def test_rrf_deduplicates_each_ranking():
    assert rrf([["a", "a", "b"], ["b", "c"]])[0] == "b"


def test_persistence_filter_and_citation_validation(tmp_path):
    config = settings(tmp_path)
    store = Store(tmp_path)
    chunks = split_document("制度.md", "第一条 报销需要发票".encode())
    store.upsert(chunks); store.upsert(chunks)
    assert len(Store(tmp_path).chunks()) == 1
    retriever = Retriever(config, store)
    assert retriever.search("报销", "nonexistent") == []
    generator = Generator(config, retriever)
    hits = [Hit(chunk=chunks[0], score=0.9)]
    assert generator.validate_answer(ModelAnswer(answer="编造", citations=["fake"]), hits).refused
    assert generator.validate_answer(ModelAnswer(answer="无引用"), hits).refused
    good = generator.validate_answer(ModelAnswer(answer="需要发票", citations=[chunks[0].chunk_id]), hits)
    assert good.citations[0].document_name == "制度.md"
    assert generator.answer(ChatRequest(question="宇宙飞船燃料")).refused


def test_api_upload_sse_source_feedback(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.get('/health').json()['mode'] == 'demo'
        assert client.get('/api/health').json()['mode'] == 'demo'
        assert client.get('/').status_code == 200
        assert client.get('/api/documents').status_code == 200
        fixture = Path("examples/internal_company_policies.md").read_bytes()
        response = client.post('/documents', files={'file': ('制度.md', fixture)})
        assert response.status_code == 201
        doc_id = response.json()['doc_id']
        assert client.get(f'/documents/{doc_id}').status_code == 200
        response = client.post('/chat', json={'question': '差旅报销需要哪些材料？'})
        assert 'event: answer' in response.text and 'event: done' in response.text
        import json
        frames = response.text.split('\n\n')
        frame = next(f for f in frames if 'event: answer' in f)
        answer = json.loads(frame.split('data: ', 1)[1])
        assert not answer['refused'] and answer['citations']
        cid = answer['citations'][0]['chunk_id']
        assert client.get(f'/chunks/{cid}').status_code == 200
        assert client.post('/feedback', json={'request_id': answer['request_id'], 'rating': 'down'}).status_code == 201
        assert client.post('/chat', json={'question': ' '}).status_code == 422
        assert client.post('/documents', files={'file': ('bad.exe', b'bad')}).status_code == 422
        assert client.post('/documents', files={'file': ('empty.md', b'')}).status_code == 422
        assert client.get('/chunks/missing').status_code == 404


def test_real_mode_requires_key(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        Settings(_env_file=None, app_mode="real", llm_api_key="", data_dir=tmp_path)


def test_bm25_cache_reused_and_invalidated_on_ingest(tmp_path, monkeypatch):
    import app.retrieval as retrieval_mod

    build_calls = 0
    real_bm25 = retrieval_mod.BM25Okapi

    def counting_bm25(corpus):
        nonlocal build_calls
        build_calls += 1
        return real_bm25(corpus)

    monkeypatch.setattr(retrieval_mod, "BM25Okapi", counting_bm25)

    config = settings(tmp_path)
    store = Store(tmp_path)
    chunks_a = split_document("制度A.md", "第一条 差旅报销须提供发票".encode())
    store.upsert(chunks_a)
    retriever = Retriever(config, store)

    assert retriever.search("差旅报销")
    assert retriever.search("发票")
    assert build_calls == 1

    chunks_b = split_document("制度B.md", "第二条 信息泄露应在一小时内报告".encode())
    store.upsert(chunks_b)
    retriever.index(chunks_b)

    hits = retriever.search("信息泄露")
    assert build_calls == 2
    assert any(h.chunk.document_name == "制度B.md" for h in hits)


def test_generator_reuses_and_closes_http_client(tmp_path):
    config = settings(tmp_path)
    store = Store(tmp_path)
    retriever = Retriever(config, store)
    generator = Generator(config, retriever)
    assert not generator.client.is_closed
    generator.close()
    assert generator.client.is_closed


def test_retrieval_variant_scoring_and_validation(tmp_path):
    import pytest

    from app.retrieval import rrf_scores

    fused = rrf_scores([["a", "b"], ["b", "c"]], k=60)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert next(iter(fused)) == "b"

    config = settings(tmp_path)
    store = Store(tmp_path)
    chunks = split_document("法典.md", "第一条 个人信息泄露须及时通知\n第二条 试用期不得超过六个月".encode())
    store.upsert(chunks)
    retriever = Retriever(config, store)

    class _FakeVector:
        def tolist(self):
            return [[0.1, 0.2]]

    class _FakeEncoder:
        def encode(self, texts, normalize_embeddings=True):
            return _FakeVector()

    class _FakeCollection:
        def query(self, query_embeddings, n_results, include, **kwargs):
            assert include == ["distances"]
            return {"ids": [[chunks[1].chunk_id, chunks[0].chunk_id]], "distances": [[0.25, 1.0]]}

    retriever.encoder = _FakeEncoder()
    retriever.collection = _FakeCollection()

    vec_hits = retriever.search("个人信息泄露", variant="vector")
    assert vec_hits[0].chunk.chunk_id == chunks[1].chunk_id
    assert vec_hits[0].score == pytest.approx(1 / 1.25)

    hybrid_hits = retriever.search("个人信息泄露", variant="hybrid")
    expected_fused = rrf_scores([
        [chunks[1].chunk_id, chunks[0].chunk_id],
        [chunks[0].chunk_id, chunks[1].chunk_id],
    ])
    assert hybrid_hits[0].score == pytest.approx(expected_fused[hybrid_hits[0].chunk.chunk_id])

    with pytest.raises(ValueError):
        retriever.search("个人信息泄露", variant="unknown")


def test_evaluation_metrics_helpers():
    from evaluation.run import percentile, reciprocal_rank

    expected = {("doc.txt", "第十条")}
    assert reciprocal_rank([("doc.txt", "第十条"), ("other.txt", "第一条")], expected) == 1.0
    assert reciprocal_rank([("other.txt", "第一条"), ("doc.txt", "第十条")], expected) == 0.5
    assert reciprocal_rank([("other.txt", "第一条")], expected) == 0.0
    assert percentile([10, 20, 30, 40, 50], 0.95) == 50
    assert percentile([], 0.95) is None


def test_parent_child_context_and_deduplication():
    long_body = "甲" * 600 + "例外条款：经批准可豁免"
    chunks = split_document("长制度.md", ("第一章 总则\n第一条 " + long_body + "\n第二条 简短条款").encode())
    first_clause = [c for c in chunks if c.clause == "第一条"]
    second_clause = [c for c in chunks if c.clause == "第二条"]
    assert len(first_clause) >= 2
    assert all("例外条款：经批准可豁免" in c.parent_text for c in first_clause)
    assert second_clause[0].parent_text == ""

    sources = Generator.build_sources([
        Hit(chunk=first_clause[0], score=0.9),
        Hit(chunk=first_clause[1], score=0.8),
        Hit(chunk=second_clause[0], score=0.7),
    ])
    assert len(sources) == 2
    assert "例外条款：经批准可豁免" in sources[0]["text"]
    assert sources[0]["chunk_id"] == first_clause[0].chunk_id
    assert "parent_text" not in sources[0]


def test_metadata_prefiltering(tmp_path):
    config = settings(tmp_path)
    store = Store(tmp_path)
    old_doc = split_document(
        "old_policy.md",
        "第一章 差旅\n第一条 报销标准为每人每天三百元".encode(),
        effective_date="2020-01-01",
    )
    new_doc = split_document(
        "new_policy.md",
        "第一章 差旅\n第一条 报销标准为每人每天五百元\n第二章 安全\n第二条 泄露在一小时内报告".encode(),
        effective_date="2025-06-01",
    )
    store.upsert(old_doc + new_doc)
    retriever = Retriever(config, store)

    hits_latest = retriever.search("报销标准", effective_date_from="2024-01-01")
    assert hits_latest and all(h.chunk.document_name == "new_policy.md" for h in hits_latest)

    hits_doc = retriever.search("报销标准", document_name="old_policy.md")
    assert hits_doc and all(h.chunk.document_name == "old_policy.md" for h in hits_doc)

    hits_chapter = retriever.search("报告", chapter="安全")
    assert hits_chapter and all("安全" in h.chunk.chapter for h in hits_chapter)

    assert retriever.search("报销标准", effective_date_from="2030-01-01") == []


def test_insufficient_empty_answer_and_fenced_json(tmp_path):
    config = settings(tmp_path)
    store = Store(tmp_path)
    chunks = split_document("制度.md", "第一条 报销需要发票".encode())
    store.upsert(chunks)
    retriever = Retriever(config, store)
    generator = Generator(config, retriever)
    hits = [Hit(chunk=chunks[0], score=0.9)]

    empty_refusal = ModelAnswer.model_validate_json('{"answer":"","citations":[],"insufficient":true}')
    res = generator.validate_answer(empty_refusal, hits)
    assert res.refused and res.reason == "insufficient_evidence"

    fenced = '```json\n{"answer":"需要发票","citations":["' + chunks[0].chunk_id + '"],"insufficient":false}\n```'
    parsed = ModelAnswer.model_validate_json(generator._strip_json_fence(fenced))
    ok = generator.validate_answer(parsed, hits)
    assert not ok.refused and ok.answer == "需要发票"
    generator.close()
