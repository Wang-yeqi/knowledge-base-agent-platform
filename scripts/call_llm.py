from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Call an OpenAI-compatible chat model.")
    parser.add_argument("prompt", nargs="*", help="Prompt text")
    parser.add_argument("--system", default="You are a concise assistant.")
    args = parser.parse_args()

    prompt = " ".join(args.prompt).strip() or "用一句话解释 RAG。"
    settings = get_settings()
    if not settings.deepseek_api_key:
        print("DEEPSEEK_API_KEY is empty. Fill it in .env first.")
        return 1

    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": args.system},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "stream": False,
    }
    headers = {"Authorization": f"Bearer {settings.deepseek_api_key}"}

    try:
        with httpx.Client(timeout=settings.llm_timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        print(f"HTTP {exc.response.status_code}: {exc.response.text[:500]}")
        return 1
    except httpx.HTTPError as exc:
        print(f"Request failed: {exc}")
        return 1

    data = response.json()
    print(data["choices"][0]["message"]["content"])
    if usage := data.get("usage"):
        print("\nusage:", json.dumps(usage, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
