"""Client for the frozen LLM (simulator, evaluator, annotator) behind an OpenAI-style API."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import httpx

Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    pass


class ChatLLM(Protocol):
    def chat(self, messages: Messages, *, temperature: float = 0.0, max_tokens: int = 512,
             seed: int | None = None, schema: dict | None = None) -> str: ...


class OpenAIChat:
    """Works with vLLM, SGLang, llama.cpp server or a hosted endpoint."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: float = 300,
                 retries: int = 4, disable_thinking: bool = True):
        self.model, self.retries, self.disable_thinking = model, retries, disable_thinking
        self.http = httpx.Client(
            base_url=base_url.rstrip("/") + "/", timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
            limits=httpx.Limits(max_connections=512, max_keepalive_connections=512),
        )

    def chat(self, messages, *, temperature=0.0, max_tokens=512, seed=None, schema=None) -> str:
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": max_tokens}
        if seed is not None:
            body["seed"] = seed
        if schema is not None:  # constrained decoding
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
        if self.disable_thinking:
            # Qwen3.x thinks by default; the paper's prompts forbid reasoning output.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        error: Exception | None = None
        for attempt in range(self.retries):
            try:
                r = self.http.post("chat/completions", json=body)
                if r.status_code < 500 and r.status_code != 429:
                    if r.is_error:
                        raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                    return r.json()["choices"][0]["message"]["content"] or ""
                error = LLMError(f"HTTP {r.status_code}")
            except httpx.TransportError as e:
                error = e
            time.sleep(min(2**attempt, 20))
        raise LLMError(f"request failed after {self.retries} attempts: {error}")


def parallel(fn: Callable, items: Sequence, workers: int = 64) -> list:
    """Ordered parallel map. Exceptions of type LLMError are returned in place."""

    def guarded(x):
        try:
            return fn(x)
        except LLMError as e:
            return e

    if len(items) <= 1 or workers <= 1:
        return [guarded(x) for x in items]
    with ThreadPoolExecutor(min(workers, len(items))) as pool:
        return list(pool.map(guarded, items))
