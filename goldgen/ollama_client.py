"""Ollama chat client. JSON-only responses with retries."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        timeout_sec: int = 180,
        json_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.json_retries = json_retries

    def chat_json(
        self,
        model: str,
        system: str,
        user: str,
    ) -> dict[str, Any]:
        last_error = "unknown"
        attempts = self.json_retries + 1
        for i in range(attempts):
            try:
                raw = self._chat(model, system, user, format_json=True)
            except OllamaError as exc:
                last_error = str(exc)
                if i + 1 >= attempts:
                    raise
                continue
            parsed = _extract_json(raw)
            if parsed is not None:
                return parsed
            last_error = f"invalid JSON: {raw[:200]}"
        raise OllamaError(last_error)

    def chat_text(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        options: dict[str, Any] | None = None,
    ) -> str:
        """자유 형식 chat (벤치마크 생성용)."""
        return self._chat_messages(model, messages, format_json=False, options=options)

    def _chat(self, model: str, system: str, user: str, *, format_json: bool = True) -> str:
        return self._chat_messages(
            model,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            format_json=format_json,
        )

    def _chat_messages(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        format_json: bool,
        options: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": messages,
        }
        if format_json:
            payload["format"] = "json"
        if options:
            payload["options"] = options
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except TimeoutError as exc:
            raise OllamaError(
                f"Ollama 응답 시간 초과 ({self.timeout_sec}s, {self.base_url})"
            ) from exc
        except urllib.error.HTTPError as exc:
            raise OllamaError(
                f"Ollama HTTP {exc.code}: {exc.reason} ({self.base_url})"
            ) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason if not isinstance(exc.reason, TimeoutError) else "timed out"
            if isinstance(exc.reason, TimeoutError) or "timed out" in str(exc).lower():
                raise OllamaError(
                    f"Ollama 응답 시간 초과 ({self.timeout_sec}s, {self.base_url})"
                ) from exc
            raise OllamaError(
                f"Ollama 연결 실패 ({self.base_url}): {reason}. ollama serve 후 모델을 pull 하세요."
            ) from exc
        message = body.get("message") or {}
        return str(message.get("content") or "")


def _extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            obj = json.loads(text[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
