from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services.llm import LLMError, chat_completion
from app.services.retrieval import RetrievedChunk, retrieve
from app.services.tools import TOOL_SCHEMAS, execute_tool

logger = logging.getLogger(__name__)
CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass
class AgentResult:
    answer: str
    route: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    grounded: bool = False


def route_question(question: str) -> str:
    q = question.strip().lower()
    if re.search(r"https?://", q):
        return "tool"
    if any(keyword in q for keyword in ["计算", "算一下", "等于多少", "多少钱"]):
        return "tool"
    if any(keyword in q for keyword in ["查询数据库", "执行sql", "数据库查询", "多少条记录"]):
        return "tool"
    if q in {"你好", "嗨", "hi", "hello", "在吗"}:
        return "chitchat"
    return "kb"


def _build_citations(results: list[RetrievedChunk]) -> list[dict[str, Any]]:
    return [
        {
            "index": index,
            "chunk_id": item.chunk_id,
            "document_id": item.document_id,
            "filename": item.filename,
            "page": item.page,
            "score": round(item.score, 6),
            "snippet": item.content[:300],
        }
        for index, item in enumerate(results, start=1)
    ]


def _cited_indexes(answer: str) -> set[int]:
    return {int(match) for match in CITATION_RE.findall(answer)}


def _extractive_answer(results: list[RetrievedChunk]) -> str:
    top = results[0]
    return f"根据检索到的资料：{top.content[:600]} [1]"


def _kb_answer(db: Session, question: str, history: list[dict[str, Any]]) -> AgentResult:
    settings = get_settings()
    results = retrieve(db, question, settings.retrieval_top_k)
    if not results:
        return AgentResult(
            answer="知识库中没有找到相关内容。请先上传文档，或换一个问法。",
            route="kb",
            grounded=False,
        )

    citations = _build_citations(results)
    if settings.mock_ai:
        return AgentResult(
            answer="（MOCK 模式）" + _extractive_answer(results),
            route="kb",
            citations=citations[:1],
            grounded=True,
        )

    context = "\n\n".join(
        f"[{index}] 来源：{item.filename} 第 {item.page or '?'} 页\n{item.content}"
        for index, item in enumerate(results, start=1)
    )
    system_prompt = (
        "你是企业知识库助手。只能依据下面提供的资料回答，不要使用资料外的知识。"
        "每个关键结论后必须标注引用编号，例如 [1]。"
        "如果资料不足以回答，请明确说“资料中没有足够信息”，不要编造。\n\n"
        f"资料：\n{context}"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": question},
    ]

    try:
        response = chat_completion(messages, temperature=0.2)
        answer = response["content"].strip()
        usage = response.get("usage") or {}
    except LLMError as exc:
        logger.warning("LLM failed, falling back to extractive answer: %s", exc)
        return AgentResult(
            answer=f"LLM 不可用，返回检索到的内容：\n\n{_extractive_answer(results)}",
            route="kb",
            citations=citations[:1],
            grounded=True,
        )

    if not _cited_indexes(answer) & set(range(1, len(results) + 1)):
        messages.append({"role": "assistant", "content": answer})
        messages.append(
            {
                "role": "user",
                "content": "请重写答案：每个关键结论后必须加 [编号]，并且只使用资料中的内容。",
            }
        )
        try:
            retry = chat_completion(messages, temperature=0.1)
            if retry["content"].strip():
                answer = retry["content"].strip()
                usage = retry.get("usage") or usage
        except LLMError as exc:
            logger.warning("Retry failed: %s", exc)

    cited = _cited_indexes(answer) & set(range(1, len(results) + 1))
    if cited:
        citations = [item for item in citations if item["index"] in cited]
    return AgentResult(
        answer=answer,
        route="kb",
        citations=citations,
        usage=usage,
        grounded=bool(cited),
    )


def _mock_tool_answer(db: Session, question: str) -> AgentResult:
    url_match = re.search(r"https?://\S+", question)
    if url_match:
        try:
            result = execute_tool(db, "http_fetch", {"url": url_match.group(0)})
            return AgentResult(
                answer=f"（MOCK 模式）网页抓取结果：{json.dumps(result, ensure_ascii=False)[:800]}",
                route="tool",
                grounded=True,
            )
        except Exception as exc:
            return AgentResult(answer=f"（MOCK 模式）抓取失败：{exc}", route="tool")

    expression = re.sub(r"[^0-9+\-*/().\s]", "", question)
    if re.search(r"\d", expression) and any(op in expression for op in "+-*/"):
        try:
            result = execute_tool(db, "calculator", {"expression": expression})
            return AgentResult(
                answer=f"（MOCK 模式）计算结果：{result['result']}",
                route="tool",
                grounded=True,
            )
        except Exception as exc:
            return AgentResult(answer=f"（MOCK 模式）计算失败：{exc}", route="tool")

    return AgentResult(
        answer=(
            "（MOCK 模式）工具路由已触发。配置真实 LLM API Key 后"
            "可执行 SQL / 网页抓取等工具调用。"
        ),
        route="tool",
    )


def _tool_agent(db: Session, question: str, history: list[dict[str, Any]]) -> AgentResult:
    settings = get_settings()
    if settings.mock_ai:
        return _mock_tool_answer(db, question)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "你是工具 Agent。可以调用工具获取信息；最后用中文回答，并说明关键结果。",
        },
        *history,
        {"role": "user", "content": question},
    ]
    last_usage: dict[str, Any] = {}

    for _ in range(settings.agent_max_steps):
        try:
            response = chat_completion(messages, tools=TOOL_SCHEMAS, temperature=0.1)
        except LLMError as exc:
            return AgentResult(answer=f"LLM 不可用：{exc}", route="tool")

        last_usage = response.get("usage") or last_usage
        tool_calls = response.get("tool_calls") or []
        if not tool_calls:
            return AgentResult(
                answer=response["content"].strip() or "工具调用结束，但没有生成答案。",
                route="tool",
                usage=last_usage,
                grounded=True,
            )

        messages.append(
            {
                "role": "assistant",
                "content": response["content"],
                "tool_calls": tool_calls,
            }
        )
        for call in tool_calls:
            function = call.get("function") or {}
            name = function.get("name") or ""
            raw_arguments = function.get("arguments") or "{}"
            if isinstance(raw_arguments, dict):
                arguments = raw_arguments
            else:
                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError:
                    arguments = {}
            try:
                result = execute_tool(db, name, arguments)
            except Exception as exc:
                result = {"error": str(exc)}
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": json.dumps(result, ensure_ascii=False, default=str)[:6000],
                }
            )

    return AgentResult(
        answer="工具 Agent 超过最大步数，未得到最终答案。",
        route="tool",
        usage=last_usage,
        grounded=False,
    )


def answer_question(
    db: Session,
    question: str,
    history: list[dict[str, Any]] | None = None,
) -> AgentResult:
    history = history or []
    route = route_question(question)
    if route == "chitchat":
        return AgentResult(
            answer="你好！我是 A1 企业知识库助手。可以先上传文档，再问我问题。",
            route="chitchat",
            grounded=True,
        )
    if route == "tool":
        return _tool_agent(db, question, history)
    return _kb_answer(db, question, history)
