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
        assert client.get('/').status_code == 200
        fixture = Path("examples/示例内部制度.md").read_bytes()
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
