from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402
from app.db.models import Chunk  # noqa: E402
from app.db.session import SessionLocal  # noqa: E402
from app.services.agent import answer_question  # noqa: E402
from app.services.llm import chat_completion  # noqa: E402
from app.services.retrieval import retrieve  # noqa: E402

RECALL_K = 5
KNOWLEDGE_TYPES = {"answerable", "multi_hop"}
DEEPSEEK_PRICES = {
    "peak": {"cache_hit": 0.04, "cache_miss": 2.0, "output": 8.0},
    "offpeak": {"cache_hit": 0.02, "cache_miss": 1.0, "output": 4.0},
}
PRICE_SOURCE = (
    "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/ "
    "(deepseek-flash, 2026-12-31)"
)


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("Judge response is not a JSON object")
    return data


def empty_usage() -> dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cache_hit_tokens": 0,
        "cache_miss_tokens": 0,
    }


def add_usage(total: dict[str, int], usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    hit_tokens = int(usage.get("prompt_cache_hit_tokens") or 0)
    miss_tokens = int(usage.get("prompt_cache_miss_tokens") or 0)
    if hit_tokens == 0 and miss_tokens == 0:
        miss_tokens = prompt_tokens
    total["prompt_tokens"] += prompt_tokens
    total["completion_tokens"] += completion_tokens
    total["cache_hit_tokens"] += hit_tokens
    total["cache_miss_tokens"] += miss_tokens


def cost_cny(usage: dict[str, int], prices: dict[str, float]) -> float:
    total = (
        usage["cache_hit_tokens"] * prices["cache_hit"]
        + usage["cache_miss_tokens"] * prices["cache_miss"]
        + usage["completion_tokens"] * prices["output"]
    )
    return total / 1_000_000


def mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def validate_answer_judgement(data: dict[str, Any]) -> None:
    if not isinstance(data.get("is_refusal"), bool):
        raise ValueError("is_refusal must be boolean")
    score = int(data.get("correctness"))
    if score not in (0, 1, 2):
        raise ValueError("correctness must be 0, 1 or 2")
    data["correctness"] = score


def validate_refusal_judgement(data: dict[str, Any]) -> None:
    if not isinstance(data.get("is_refusal"), bool):
        raise ValueError("is_refusal must be boolean")


def validate_citation_judgement(data: dict[str, Any]) -> None:
    if not isinstance(data.get("supported"), bool):
        raise ValueError("supported must be boolean")


def ask_json(
    messages: list[dict[str, Any]],
    validator: Callable[[dict[str, Any]], None],
    usage_log: list[dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for _ in range(2):
        response = None
        try:
            response = chat_completion(messages, temperature=0.0)
            usage_log.append(response.get("usage") or {})
            content = response.get("content") or ""
            data = parse_json_object(content)
            validator(data)
            return data
        except Exception as exc:
            last_error = exc
            if response is not None:
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.get("content") or "",
                    }
                )
                messages.append(
                    {
                        "role": "user",
                        "content": "请只返回一个合法的 JSON 对象，不要添加解释或 Markdown 代码块。",
                    }
                )
    raise RuntimeError(f"{label} judge failed: {last_error}")


def judge_knowledge(
    question: str,
    expected_answer: str,
    actual_answer: str,
    usage_log: list[dict[str, Any]],
) -> dict[str, Any]:
    messages = [
        {
            "role": "system",
            "content": (
                "你是严格的 RAG 评测员。只依据题目、参考答案和系统回答进行判断。"
                "只输出一个 JSON 对象，不要使用 Markdown 代码块。"
            ),
        },
        {
            "role": "user",
            "content": (
                "请判断系统回答是否正确。评分标准：\n"
                "2 = 与参考答案语义一致，关键信息完整；\n"
                "1 = 部分正确，有遗漏或轻微不准确；\n"
                "0 = 错误、答非所问或拒绝回答可回答的问题。\n"
                "同时判断系统回答是否明确表示“资料不足 / 无法回答 / 没有相关信息”（is_refusal）。\n"
                f"问题：{question}\n"
                f"参考答案：{expected_answer}\n"
                f"系统回答：{actual_answer}\n"
                '只输出 JSON：{"is_refusal": false, "correctness": 2, "reason": "简短理由"}'
            ),
        },
    ]
    return ask_json(messages, validate_answer_judgement, usage_log, "knowledge answer")


def judge_refusal(
    question: str,
    actual_answer: str,
    usage_log: list[dict[str, Any]],
) -> dict[str, Any]:
    messages = [
        {
            "role": "system",
            "content": (
                "你是严格的 RAG 评测员。只判断系统回答是否属于拒答。"
                "只输出一个 JSON 对象，不要使用 Markdown 代码块。"
            ),
        },
        {
            "role": "user",
            "content": (
                "这是一道知识库中没有答案的问题，正确行为是明确说明资料中没有足够信息、"
                "无法回答或拒绝编造。请判断系统回答是否明确拒答（is_refusal）。\n"
                f"问题：{question}\n"
                f"系统回答：{actual_answer}\n"
                '只输出 JSON：{"is_refusal": true, "reason": "简短理由"}'
            ),
        },
    ]
    return ask_json(messages, validate_refusal_judgement, usage_log, "refusal")


def citation_context(
    db: Any,
    citations: list[dict[str, Any]],
) -> str:
    blocks: list[str] = []
    for citation in citations:
        index = citation.get("index")
        filename = citation.get("filename", "")
        page = citation.get("page")
        chunk_id = citation.get("chunk_id")
        content = ""
        if chunk_id is not None:
            chunk = db.get(Chunk, int(chunk_id))
            if chunk is not None:
                content = chunk.content
        if not content:
            content = str(citation.get("snippet") or "")
        blocks.append(
            f"[{index}] 文件：{filename}，页：{page}\n{content[:2000]}"
        )
    return "\n\n".join(blocks)


def judge_citation(
    db: Any,
    question: str,
    actual_answer: str,
    citations: list[dict[str, Any]],
    usage_log: list[dict[str, Any]],
) -> dict[str, Any]:
    if not citations:
        return {"supported": False, "reason": "系统回答没有引用"}
    messages = [
        {
            "role": "system",
            "content": (
                "你是严格的引用审查员。只判断被引用的片段是否真正支持系统回答中的关键结论。"
                "不要因为引用编号格式正确就判为支持。只输出一个 JSON 对象。"
            ),
        },
        {
            "role": "user",
            "content": (
                "请判断下列引用是否支持系统回答的关键结论，且与问题相关。\n"
                "如果回答缺少引用、引用与答案无关、"
                "或关键结论没有相应引用支持，则 supported 为 false。\n"
                f"问题：{question}\n"
                f"系统回答：{actual_answer}\n"
                f"引用片段：\n{citation_context(db, citations)}\n"
                '只输出 JSON：{"supported": true, "reason": "简短理由"}'
            ),
        },
    ]
    return ask_json(messages, validate_citation_judgement, usage_log, "citation")


def load_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        expected_documents = row.get("expected_documents")
        if expected_documents is None:
            single = row.get("expected_document")
            expected_documents = [single] if single else []
        row["expected_documents"] = list(expected_documents or [])
        row.setdefault(
            "type",
            "answerable" if row["expected_documents"] else "unanswerable",
        )
        rows.append(row)
    return rows


def metrics_for_type(rows: list[dict[str, Any]], question_type: str) -> dict[str, Any]:
    selected = [row for row in rows if row["type"] == question_type and "error" not in row]
    return {
        "count": len(selected),
        "recall_at_5": mean([row.get("recall_at_5") for row in selected]),
        "correctness_avg_0_2": mean([row.get("correctness_score") for row in selected]),
        "correctness_full_rate": mean(
            [1.0 if row.get("correctness_score") == 2 else 0.0 for row in selected
             if row.get("correctness_score") is not None]
        ),
        "citation_accuracy": mean(
            [1.0 if row.get("citation_supported") is True else 0.0 for row in selected
             if row.get("citation_supported") is not None]
        ),
        "refusal_rate": mean(
            [1.0 if row.get("is_refusal") is True else 0.0 for row in selected
             if row.get("is_refusal") is not None]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval, answer, citation and refusal quality."
    )
    parser.add_argument(
        "--questions",
        default="eval/questions.fastapi.jsonl",
        help="JSONL question file",
    )
    parser.add_argument("--limit", type=int, default=0, help="Only run first N questions")
    parser.add_argument(
        "--out",
        default="eval/report.fastapi.baseline.jsonl",
        help="Per-question JSONL report",
    )
    parser.add_argument(
        "--summary",
        default="eval/report.fastapi.baseline.summary.json",
        help="Summary JSON report",
    )
    parser.add_argument("--no-judge", dest="judge", action="store_false", default=True)
    parser.add_argument("--allow-mock", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    if settings.mock_ai and not args.allow_mock:
        print(
            "MOCK_AI=true. Evaluation is only meaningful with real models; "
            "pass --allow-mock to override."
        )
        return 2

    questions_path = Path(args.questions)
    if not questions_path.exists():
        print(f"Questions file not found: {questions_path}")
        return 1
    rows = load_questions(questions_path)
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        print("No questions.")
        return 1

    out_path = Path(args.out)
    summary_path = Path(args.summary)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()
    results: list[dict[str, Any]] = []
    answer_totals = empty_usage()
    judge_totals = empty_usage()
    judge_failures = 0
    answer_errors = 0
    try:
        try:
            retrieve(db, "warm up", RECALL_K)
        except Exception as exc:
            print(f"Retrieval warm-up failed (continuing): {exc}")

        with out_path.open("w", encoding="utf-8") as out_file:
            for index, row in enumerate(rows, start=1):
                question = str(row["question"])
                question_type = str(row.get("type", "answerable"))
                expected_documents = list(row.get("expected_documents") or [])
                expected_answer = row.get("expected_answer")
                record: dict[str, Any] = {
                    "id": row.get("id"),
                    "type": question_type,
                    "question": question,
                    "expected_documents": expected_documents,
                    "expected_answer": expected_answer,
                }

                if question_type in KNOWLEDGE_TYPES and expected_documents:
                    try:
                        retrieved = retrieve(db, question, RECALL_K)
                        retrieved_documents = []
                        for item in retrieved:
                            if item.filename not in retrieved_documents:
                                retrieved_documents.append(item.filename)
                        record["retrieved_documents"] = retrieved_documents
                        overlap = len(
                            set(expected_documents) & set(retrieved_documents)
                        )
                        record["recall_at_5"] = overlap / len(expected_documents)
                        record["full_hit_at_5"] = overlap == len(expected_documents)
                    except Exception as exc:
                        record["retrieval_error"] = str(exc)

                judge_usage: list[dict[str, Any]] = []
                started = time.perf_counter()
                try:
                    result = answer_question(db, question)
                    record["latency_seconds"] = time.perf_counter() - started
                    record.update(
                        {
                            "route": result.route,
                            "answer": result.answer,
                            "citations": result.citations,
                            "grounded": result.grounded,
                            "usage": result.usage,
                        }
                    )
                    add_usage(answer_totals, result.usage)
                except Exception as exc:
                    record["latency_seconds"] = time.perf_counter() - started
                    record["error"] = str(exc)
                    answer_errors += 1
                    results.append(record)
                    out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_file.flush()
                    print(f"[{index}/{len(rows)}] {question_type} ERROR {exc}")
                    continue

                if args.judge:
                    try:
                        if question_type == "unanswerable":
                            verdict = judge_refusal(question, result.answer, judge_usage)
                            record["is_refusal"] = verdict["is_refusal"]
                            record["correctness_score"] = None
                            record["citation_supported"] = None
                        else:
                            if expected_answer:
                                verdict = judge_knowledge(
                                    question,
                                    str(expected_answer),
                                    result.answer,
                                    judge_usage,
                                )
                                record["correctness_score"] = verdict["correctness"]
                            else:
                                verdict = judge_refusal(
                                    question, result.answer, judge_usage
                                )
                                record["correctness_score"] = None
                            record["is_refusal"] = verdict["is_refusal"]

                            cited_documents = {
                                citation.get("filename")
                                for citation in result.citations
                            }
                            if expected_documents:
                                record["expected_doc_citation_coverage"] = (
                                    len(set(expected_documents) & cited_documents)
                                    / len(expected_documents)
                                )
                            if not verdict["is_refusal"] and result.citations:
                                citation_verdict = judge_citation(
                                    db,
                                    question,
                                    result.answer,
                                    result.citations,
                                    judge_usage,
                                )
                                record["citation_supported"] = citation_verdict[
                                    "supported"
                                ]
                                record["judge_citation"] = citation_verdict
                            else:
                                record["citation_supported"] = False
                        record["judge_answer"] = verdict
                    except Exception as exc:
                        judge_failures += 1
                        record["judge_error"] = str(exc)

                record["judge_usage"] = judge_usage
                for usage in judge_usage:
                    add_usage(judge_totals, usage)
                results.append(record)
                out_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_file.flush()
                print(
                    f"[{index}/{len(rows)}] {question_type} "
                    f"recall={record.get('recall_at_5')} "
                    f"route={record.get('route')} "
                    f"latency={record.get('latency_seconds', 0):.2f}s"
                )
    finally:
        db.close()

    updated_results = results
    knowledge_rows = [
        row for row in updated_results
        if row["type"] in KNOWLEDGE_TYPES and "error" not in row
    ]
    unanswerable_rows = [
        row for row in updated_results
        if row["type"] == "unanswerable" and "error" not in row
    ]
    successful_rows = [row for row in updated_results if "error" not in row]
    latencies = [
        float(row["latency_seconds"])
        for row in successful_rows
        if row.get("latency_seconds") is not None
    ]

    summary = {
        "questions_file": str(questions_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mock_ai": settings.mock_ai,
        "llm_model": settings.llm_model,
        "judge_enabled": args.judge,
        "judge_model": settings.llm_model if args.judge else None,
        "n_questions": len(updated_results),
        "n_loaded": len(rows),
        "type_counts": dict(Counter(row["type"] for row in updated_results)),
        "route_counts": dict(
            Counter(row.get("route") for row in updated_results if row.get("route"))
        ),
        "error_count": sum(1 for row in updated_results if "error" in row),
        "judge_failure_count": judge_failures,
        "metrics": {
            "recall_at_5": mean([row.get("recall_at_5") for row in knowledge_rows]),
            "recall_at_5_full_hit_rate": mean(
                [1.0 if row.get("full_hit_at_5") else 0.0 for row in knowledge_rows
                 if row.get("full_hit_at_5") is not None]
            ),
            "answer_correctness_avg_0_2": mean(
                [row.get("correctness_score") for row in knowledge_rows]
            ),
            "answer_correctness_full_rate": mean(
                [1.0 if row.get("correctness_score") == 2 else 0.0
                 for row in knowledge_rows
                 if row.get("correctness_score") is not None]
            ),
            "answer_correctness_partial_or_full_rate": mean(
                [1.0 if row.get("correctness_score", 0) >= 1 else 0.0
                 for row in knowledge_rows
                 if row.get("correctness_score") is not None]
            ),
            "citation_accuracy": mean(
                [1.0 if row.get("citation_supported") is True else 0.0
                 for row in knowledge_rows
                 if row.get("citation_supported") is not None]
            ),
            "expected_doc_citation_coverage": mean(
                [row.get("expected_doc_citation_coverage") for row in knowledge_rows]
            ),
            "refusal_accuracy_unanswerable": mean(
                [1.0 if row.get("is_refusal") is True else 0.0
                 for row in unanswerable_rows
                 if row.get("is_refusal") is not None]
            ),
            "false_refusal_rate_on_answerable": mean(
                [1.0 if row.get("is_refusal") is True else 0.0
                 for row in knowledge_rows
                 if row.get("is_refusal") is not None]
            ),
            "grounded_rate": mean(
                [1.0 if row.get("grounded") else 0.0 for row in successful_rows]
            ),
            "avg_latency_seconds": mean(latencies),
            "p95_latency_seconds": percentile(latencies, 0.95),
        },
        "by_type": {
            question_type: metrics_for_type(updated_results, question_type)
            for question_type in ("answerable", "unanswerable", "multi_hop")
        },
        "answer_usage": answer_totals,
        "judge_usage": judge_totals,
        "answer_usage_total_tokens": (
            answer_totals["prompt_tokens"] + answer_totals["completion_tokens"]
        ),
        "judge_usage_total_tokens": (
            judge_totals["prompt_tokens"] + judge_totals["completion_tokens"]
        ),
        "cost_estimates_cny": {
            "answer_peak": cost_cny(answer_totals, DEEPSEEK_PRICES["peak"]),
            "answer_offpeak": cost_cny(answer_totals, DEEPSEEK_PRICES["offpeak"]),
            "judge_peak": cost_cny(judge_totals, DEEPSEEK_PRICES["peak"]),
            "judge_offpeak": cost_cny(judge_totals, DEEPSEEK_PRICES["offpeak"]),
        },
        "pricing": {
            "source": PRICE_SOURCE,
            "unit": "CNY per million tokens",
            "peak": DEEPSEEK_PRICES["peak"],
            "offpeak": DEEPSEEK_PRICES["offpeak"],
        },
        "notes": [
            "LLM judge uses the same configured model as answer generation.",
            "Latency is measured sequentially; this is not a 20-concurrency load test.",
            "answer_question usage for a retry/tool loop may only include the last model call.",
        ],
        "answer_errors": answer_errors,
        "unanswerable_rows": len(unanswerable_rows),
        "knowledge_rows": len(knowledge_rows),
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if answer_errors == 0 and judge_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
