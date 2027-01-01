from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402


def post_json(url: str, api_key: str, payload: dict[str, Any]) -> tuple[int | None, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=30)
    except httpx.HTTPError as exc:
        return None, f"request failed: {exc}"
    if response.status_code >= 400:
        return response.status_code, response.text[:300]
    try:
        return response.status_code, response.json()
    except ValueError:
        return response.status_code, response.text[:300]


def main() -> int:
    settings = get_settings()
    print(f"MOCK_AI={settings.mock_ai}")
    print(f"deepseek key present: {bool(settings.deepseek_api_key)}")
    print(f"embedding key present: {bool(settings.embedding_api_key)}")
    ok = True

    embed_url = settings.embedding_base_url.rstrip("/") + "/embeddings"
    status, data = post_json(
        embed_url,
        settings.embedding_api_key,
        {"model": settings.embedding_model, "input": ["embedding connectivity test"]},
    )
    if status == 200 and isinstance(data, dict) and data.get("data"):
        dim = len(data["data"][0]["embedding"])
        print(f"Embedding API: OK ({status}), model={data.get('model')}, dim={dim}")
    else:
        ok = False
        print(f"Embedding API: FAIL, status={status}, detail={str(data)[:300]}")

    chat_url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    status, data = post_json(
        chat_url,
        settings.deepseek_api_key,
        {
            "model": settings.llm_model,
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 4,
            "temperature": 0,
        },
    )
    if status == 200 and isinstance(data, dict) and data.get("choices"):
        reply = data["choices"][0]["message"]["content"]
        print(f"Chat API: OK ({status}), model={data.get('model')}, reply={reply!r}")
    else:
        ok = False
        print(f"Chat API: FAIL, status={status}, detail={str(data)[:300]}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
