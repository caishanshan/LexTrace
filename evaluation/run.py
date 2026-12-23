"""运行检索与问答评测。

示例：
    python -m evaluation.run
    python -m evaluation.run --dataset evaluation/legal_questions.jsonl \\
        --output evaluation/results/legal_real_report.json
"""
import argparse
import json
import math
import time
from pathlib import Path

from app.config import Settings
from app.generation import Generator
from app.retrieval import Retriever
from app.schemas import ChatRequest
from app.storage import Store


def percentile(values: list[float], ratio: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * ratio) - 1))
    return ordered[index]


def reciprocal_rank(found_sources: list[tuple[str, str]],
                    expected_sources: set[tuple[str, str]]) -> float:
    for rank, source in enumerate(found_sources, 1):
        if source in expected_sources:
            return 1.0 / rank
    return 0.0


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/questions.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/results/report.json"))
    args = parser.parse_args()
    settings = Settings()
    store = Store(settings.data_dir)
    if not store.chunks():
        raise SystemExit(
            "知识库为空。请先上传 examples/internal_company_policies.md，"
            "或运行 python scripts/ingest_corpus.py 入库法律语料。"
        )
    retriever = Retriever(settings, store)
    generator = Generator(settings, retriever)
    rows = []
    latencies_ms: list[float] = []
    tokens_used: list[int] = []
    variants = ["vector", "hybrid", "rerank"] if settings.app_mode == "real" else ["rerank"]
    try:
        for line in args.dataset.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            start = time.perf_counter()
            answer = generator.answer(ChatRequest(question=item["question"]))
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            latencies_ms.append(latency_ms)
            if "total_tokens" in answer.usage:
                tokens_used.append(answer.usage["total_tokens"])
            expected = {(source["document_name"], source["clause"])
                        for source in item["expected_sources"]}
            hits = {}
            rr = {}
            for variant in variants:
                found = retriever.search(item["question"], variant=variant)
                found_sources = [(h.chunk.document_name, h.chunk.clause) for h in found]
                if expected:
                    hits[variant] = bool(expected & set(found_sources))
                    rr[variant] = reciprocal_rank(found_sources, expected)
                else:
                    hits[variant] = None
                    rr[variant] = None
            rows.append({
                **item,
                "hit_at_5": hits,
                "reciprocal_rank_at_5": rr,
                "latency_ms": latency_ms,
                "result": answer.model_dump(),
                "human_faithfulness": None,
                "human_notes": "",
            })
    finally:
        generator.close()
    positive = [row for row in rows if row["expected_sources"]]
    negative = [row for row in rows if not row["expected_sources"]]
    labeled = [row for row in rows if row.get("human_faithfulness") is not None]
    report = {
        "mode": settings.app_mode,
        "dataset": str(args.dataset),
        "note": "confidence 不是答案正确概率；忠实度建议结合人工抽检与 LLM-as-Judge 校验。",
        "top_n": settings.top_n,
        "total_questions": len(rows),
        "positive_questions": len(positive),
        "negative_questions": len(negative),
        "hit_rate": {v: sum(row["hit_at_5"][v] for row in positive) / len(positive)
                     if positive else None for v in variants},
        "mrr_at_5": {v: sum(row["reciprocal_rank_at_5"][v] for row in positive) / len(positive)
                     if positive else None for v in variants},
        "unanswerable_refusal_rate": sum(row["result"]["refused"] and
                                         row["result"]["reason"] != "service_error"
                                         for row in negative) / len(negative) if negative else None,
        "answerable_false_refusal_rate": sum(row["result"]["refused"] for row in positive)
                                         / len(positive) if positive else None,
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2)
        if latencies_ms else None,
        "p95_latency_ms": percentile(latencies_ms, 0.95),
        "avg_tokens": round(sum(tokens_used) / len(tokens_used), 2)
        if tokens_used else None,
        "service_errors": sum(row["result"]["reason"] == "service_error" for row in rows),
        "human_faithfulness": sum(row["human_faithfulness"] for row in labeled) / len(labeled)
                              if labeled else None,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
