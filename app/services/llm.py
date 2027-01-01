from __future__ import annotations

from typing import Any

import httpx

from app.core.config import get_settings


class LLMError(RuntimeError):
    pass


def chat_completion(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.2,
) -> dict[str, Any]:
    settings = get_settings()
    if settings.mock_ai:
        return {"content": "MOCK", "tool_calls": [], "usage": {}}

    if not settings.deepseek_api_key:
        raise LLMError("DEEPSEEK_API_KEY 为空。请在 .env 填写，或先设置 MOCK_AI=true。")

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": settings.llm_model,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    headers = {"Authorization": f"Bearer {settings.deepseek_api_key}"}
    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise LLMError(
            f"LLM API 返回 {exc.response.status_code}: {exc.response.text[:500]}"
        ) from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"LLM 请求失败: {exc}") from exc

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise LLMError(f"LLM 返回异常: {data}")
    message = choices[0].get("message") or {}
    return {
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
        "usage": data.get("usage") or {},
    }
