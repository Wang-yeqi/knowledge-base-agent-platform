from __future__ import annotations

import ast
import operator
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services.retrieval import retrieve

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_calc(expression: str) -> float:
    if len(expression) > 200:
        raise ValueError("表达式太长")

    def evaluate(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("只允许数字")
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](evaluate(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("指数太大")
            return float(_BINARY_OPS[type(node.op)](left, right))
        raise ValueError("不支持的表达式")

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError("表达式语法错误") from exc
    return evaluate(tree)


def http_fetch(url: str) -> dict[str, Any]:
    settings = get_settings()
    allowlist = [
        host.strip().lower()
        for host in settings.http_allowlist.split(",")
        if host.strip()
    ]
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("URL 不合法")
    if parsed.hostname.lower() not in allowlist:
        raise ValueError(f"域名不在白名单中: {parsed.hostname}")

    response = httpx.get(url, timeout=10, follow_redirects=True)
    response.raise_for_status()
    return {
        "url": url,
        "status": response.status_code,
        "content_type": response.headers.get("content-type", ""),
        "text": response.text[:2000],
    }


def sql_query(db: Session, query: str) -> list[dict[str, Any]]:
    sql = query.strip().rstrip(";").strip()
    if not sql.lower().startswith("select"):
        raise ValueError("只允许 SELECT")
    if ";" in sql:
        raise ValueError("不允许多条语句")
    result = db.execute(text(sql)).mappings().fetchmany(50)
    return [dict(row) for row in result]


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "kb_search",
            "description": "在企业知识库中检索与问题相关的文档片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算四则运算表达式，例如 2 + 3 * 4。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "http_fetch",
            "description": "抓取白名单域名内的网页内容。",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "执行只读 SELECT 查询，最多返回 50 行。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


def execute_tool(db: Session, name: str, arguments: dict[str, Any]) -> Any:
    if name == "kb_search":
        results = retrieve(db, str(arguments.get("query", "")), int(arguments.get("top_k", 4)))
        return [
            {
                "chunk_id": item.chunk_id,
                "filename": item.filename,
                "page": item.page,
                "content": item.content[:1000],
                "score": item.score,
            }
            for item in results
        ]
    if name == "calculator":
        return {"result": safe_calc(str(arguments.get("expression", "")))}
    if name == "http_fetch":
        return http_fetch(str(arguments.get("url", "")))
    if name == "sql_query":
        return {"rows": sql_query(db, str(arguments.get("query", "")))}
    raise ValueError(f"未知工具: {name}")
