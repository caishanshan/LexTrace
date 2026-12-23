"""python -m evaluation.run --output evaluation/results/demo.json"""
import argparse
import json
from pathlib import Path

from app.config import Settings
from app.generation import Generator
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.storage import Store


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/report.json"))
    args = parser.parse_args()
    settings = Settings()
    store = Store(settings.data_dir)
    if not store.chunks():
        raise SystemExit("知识库为空。请先上传 examples/internal_company_policies.md，或替换评测集后上传对应语料。")
    retriever = Retriever(settings, store)
    generator = Generator(settings, retriever)
    rows = []
    variants = ["vector", "hybrid", "rerank"] if settings.app_mode == "real" else ["rerank"]
    for line in args.dataset.read_text().splitlines():
        item = json.loads(line)
        answer = generator.answer(ChatRequest(question=item["question"]))
        hits = {}
        for variant in variants:
            found = retriever.search(item["question"], variant=variant)
            expected = {(source["document_name"], source["clause"]) for source in item["expected_sources"]}
            hits[variant] = (bool(expected & {(h.chunk.document_name, h.chunk.clause) for h in found})
                             if expected else None)
        rows.append({**item, "hit_at_5": hits, "result": answer.model_dump(),
                     "human_faithfulness": None, "human_notes": ""})
    positive = [row for row in rows if row["expected_sources"]]
    negative = [row for row in rows if not row["expected_sources"]]
    labeled = [row for row in rows if row.get("human_faithfulness") is not None]
    report = {
        "mode": settings.app_mode,
        "note": "演示集标签为开发示例，需人工复核；confidence 不是答案正确概率；忠实度必须人工标注。",
        "top_n": settings.top_n,
        "hit_rate": {v: sum(row["hit_at_5"][v] for row in positive) / len(positive)
                     if positive else None for v in variants},
        "unanswerable_refusal_rate": sum(row["result"]["refused"] and
                                         row["result"]["reason"] != "service_error"
                                         for row in negative) / len(negative) if negative else None,
        "answerable_false_refusal_rate": sum(row["result"]["refused"] for row in positive)
                                         / len(positive) if positive else None,
        "service_errors": sum(row["result"]["reason"] == "service_error" for row in rows),
        "human_faithfulness": sum(row["human_faithfulness"] for row in labeled) / len(labeled)
                              if labeled else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
