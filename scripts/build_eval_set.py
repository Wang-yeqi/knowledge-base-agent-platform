from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.llm import chat_completion  # noqa: E402

CORPUS_DIR = ROOT / "samples" / "fastapi_docs"

ANSWERABLE_DOCS = [
    "fastapi_tutorial_first-steps.md",
    "fastapi_tutorial_path-params.md",
    "fastapi_tutorial_query-params.md",
    "fastapi_tutorial_query-params-str-validations.md",
    "fastapi_tutorial_path-params-numeric-validations.md",
    "fastapi_tutorial_body.md",
    "fastapi_tutorial_body-multiple-params.md",
    "fastapi_tutorial_body-nested-models.md",
    "fastapi_tutorial_response-model.md",
    "fastapi_tutorial_handling-errors.md",
    "fastapi_tutorial_bigger-applications.md",
    "fastapi_tutorial_request-files.md",
    "fastapi_tutorial_request-forms.md",
    "fastapi_tutorial_request-forms-and-files.md",
    "fastapi_tutorial_dependencies_index.md",
    "fastapi_tutorial_dependencies_classes-as-dependencies.md",
    "fastapi_tutorial_dependencies_dependencies-with-yield.md",
    "fastapi_tutorial_dependencies_global-dependencies.md",
    "fastapi_tutorial_security_first-steps.md",
    "fastapi_tutorial_security_get-current-user.md",
    "fastapi_tutorial_security_simple-oauth2.md",
    "fastapi_tutorial_security_oauth2-jwt.md",
    "fastapi_tutorial_sql-databases.md",
    "fastapi_tutorial_testing.md",
    "fastapi_tutorial_cors.md",
    "fastapi_tutorial_middleware.md",
    "fastapi_tutorial_header-params.md",
    "fastapi_tutorial_cookie-params.md",
    "fastapi_tutorial_path-operation-configuration.md",
    "fastapi_tutorial_query-param-models.md",
]

MULTI_HOP_PAIRS = [
    ("fastapi_tutorial_path-params.md", "fastapi_tutorial_path-params-numeric-validations.md"),
    ("fastapi_tutorial_query-params.md", "fastapi_tutorial_query-params-str-validations.md"),
    ("fastapi_tutorial_body.md", "fastapi_tutorial_body-nested-models.md"),
    (
        "fastapi_tutorial_dependencies_index.md",
        "fastapi_tutorial_dependencies_dependencies-with-yield.md",
    ),
    ("fastapi_tutorial_security_first-steps.md", "fastapi_tutorial_security_oauth2-jwt.md"),
    (
        "fastapi_tutorial_sql-databases.md",
        "fastapi_tutorial_dependencies_dependencies-with-yield.md",
    ),
    ("fastapi_tutorial_testing.md", "fastapi_tutorial_dependencies_index.md"),
    ("fastapi_tutorial_response-model.md", "fastapi_tutorial_body-nested-models.md"),
    ("fastapi_tutorial_request-files.md", "fastapi_tutorial_request-forms-and-files.md"),
    ("fastapi_tutorial_cors.md", "fastapi_tutorial_middleware.md"),
]

UNANSWERABLE_QUESTIONS = [
    "FastAPI 如何配置 RabbitMQ 作为消息队列？",
    "FastAPI 的官方商业支持套餐价格是多少？",
    "如何用 FastAPI 部署到阿里云 Serverless 平台？",
    "FastAPI 支持哪些 GraphQL 订阅协议？",
    "FastAPI 官方推荐的私有依赖管理工具是哪一个？",
    "如何在 FastAPI 中实现双因素认证（2FA）？",
    "FastAPI 对 gRPC 的官方集成方式是什么？",
    "如何在 FastAPI 中连接 Redis 集群并设置缓存过期？",
    "FastAPI 项目采用 GPL 还是 MIT 许可证？",
    "DeepSeek API 的计费方式是什么？",
]


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1:
            raise
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM response is not a JSON object")
    return data


def generate_answerable(filename: str) -> dict[str, str]:
    content = (CORPUS_DIR / filename).read_text(encoding="utf-8")
    system = (
        "你是 FastAPI 评测集构建助手。只依据提供的文档生成问题与参考答案，"
        "不要使用文档外的知识。只输出一个合法的 JSON 对象，不要使用 Markdown 代码块。"
    )
    prompt = f"""请阅读以下 FastAPI 中文文档，写 1 道用户可能提出的问题。

要求：
1. 问题必须能仅凭该文档回答；
2. 不要问“这个文档讲了什么”之类的空泛问题；
3. 给出简洁的中文参考答案；
4. 提供文档中一句逐字出现的原文作为 evidence；
5. 输出 JSON：{{"question": "...", "answer": "...", "evidence": "..."}}

文档名：{filename}
文档正文：
{content}
"""
    response = chat_completion(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    data = extract_json(response["content"])
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    evidence = str(data.get("evidence", "")).strip()
    if not question or not answer:
        raise ValueError("Missing question or answer")
    return {"question": question, "answer": answer, "evidence": evidence}


def generate_multi_hop(primary: str, secondary: str) -> dict[str, str]:
    first = (CORPUS_DIR / primary).read_text(encoding="utf-8")
    second = (CORPUS_DIR / secondary).read_text(encoding="utf-8")
    system = (
        "你是 FastAPI 评测集构建助手。只依据提供的两篇文档生成问题与参考答案，"
        "不要使用文档外的知识。只输出一个合法的 JSON 对象，不要使用 Markdown 代码块。"
    )
    prompt = f"""请阅读以下两篇 FastAPI 中文文档，写 1 道必须结合两篇文档才能完整回答的问题。

要求：
1. 问题必须同时用到两篇文档的信息；
2. 给出简洁的中文参考答案；
3. 提供两篇文档中逐字出现的原文作为 evidence，用两个换行分隔；
4. 输出 JSON：{{"question": "...", "answer": "...", "evidence": "..."}}

文档 A：{primary}
{first}

文档 B：{secondary}
{second}
"""
    response = chat_completion(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
    )
    data = extract_json(response["content"])
    question = str(data.get("question", "")).strip()
    answer = str(data.get("answer", "")).strip()
    evidence = str(data.get("evidence", "")).strip()
    if not question or not answer:
        raise ValueError("Missing question or answer")
    return {"question": question, "answer": answer, "evidence": evidence}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the FastAPI evaluation question set.")
    parser.add_argument("--limit-answerable", type=int, default=len(ANSWERABLE_DOCS))
    parser.add_argument("--limit-multi", type=int, default=len(MULTI_HOP_PAIRS))
    parser.add_argument("--out", default="eval/questions.fastapi.jsonl")
    args = parser.parse_args()

    for name in ANSWERABLE_DOCS + [name for pair in MULTI_HOP_PAIRS for name in pair]:
        if not (CORPUS_DIR / name).exists():
            print(f"Missing corpus file: {name}")
            return 1

    rows: list[dict[str, Any]] = []
    failures = 0

    for index, filename in enumerate(ANSWERABLE_DOCS[: args.limit_answerable], start=1):
        try:
            generated = generate_answerable(filename)
            rows.append(
                {
                    "id": f"fastapi_ans_{index:03d}",
                    "type": "answerable",
                    "question": generated["question"],
                    "expected_documents": [filename],
                    "expected_answer": generated["answer"],
                    "evidence": generated["evidence"],
                }
            )
            print(f"[answerable {index}] {generated['question']}")
        except Exception as exc:
            failures += 1
            print(f"[answerable {index}] FAILED: {exc}")

    for index, question in enumerate(UNANSWERABLE_QUESTIONS, start=1):
        rows.append(
            {
                "id": f"fastapi_unans_{index:03d}",
                "type": "unanswerable",
                "question": question,
                "expected_documents": [],
                "expected_answer": None,
                "evidence": None,
            }
        )

    for index, (primary, secondary) in enumerate(
        MULTI_HOP_PAIRS[: args.limit_multi], start=1
    ):
        try:
            generated = generate_multi_hop(primary, secondary)
            rows.append(
                {
                    "id": f"fastapi_mh_{index:03d}",
                    "type": "multi_hop",
                    "question": generated["question"],
                    "expected_documents": [primary, secondary],
                    "expected_answer": generated["answer"],
                    "evidence": generated["evidence"],
                }
            )
            print(f"[multi_hop {index}] {generated['question']}")
        except Exception as exc:
            failures += 1
            print(f"[multi_hop {index}] FAILED: {exc}")

    output_path = Path(args.out)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(rows)} questions to {output_path} (failures={failures})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
