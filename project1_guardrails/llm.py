"""LLM client abstractions: deterministic MockLLMClient and local OllamaLLMClient."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


class LLMClient(Protocol):
    """Minimal chat-completion interface so guardrails stay model-agnostic."""

    def generate(self, messages: list[ChatMessage]) -> str:
        ...


class MockLLMClient:
    """Deterministic LLM stub for fast testing and demonstrating failure modes.

    You can pass scripted `responses` (FIFO queue) to test structured-output retries,
    canary leaks, output moderation, or PII scrubbing deterministically.
    """

    def __init__(self, responses: list[str] | None = None) -> None:
        self._responses = list(responses) if responses else []
        self.recorded_calls: list[list[ChatMessage]] = []

    def generate(self, messages: list[ChatMessage]) -> str:
        self.recorded_calls.append(list(messages))
        if self._responses:
            return self._responses.pop(0)

        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        expects_json = any("JSON Schema" in m.content for m in messages if m.role == "system")

        if expects_json:
            return json.dumps(
                {
                    "category": "technical",
                    "urgency": "medium",
                    "summary": "Processed masked customer inquiry safely.",
                    "answer": f"Received your request safely: {last_user[:140]}",
                    "next_steps": [
                        "Verify account status in dashboard",
                        "Contact support if issue persists",
                    ],
                    "confidence": 0.92,
                }
            )

        return (
            "Hello! I received your sanitized message and can help with that. "
            f"Summary of what I saw: {last_user[:160]}"
        )


class OllamaLLMClient:
    """Zero-dependency HTTP client for a local Ollama server (default: qwen3:4b)."""

    _THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

    def __init__(
        self,
        model: str = "qwen3:4b",
        base_url: str = "http://localhost:11434",
        timeout_seconds: float = 180.0,
        think: bool = False,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.think = think

    @classmethod
    def strip_thinking(cls, content: str) -> str:
        """Remove reasoning blocks emitted by thinking models when think=False."""
        cleaned = cls._THINK_BLOCK_RE.sub("", content)
        # Some Ollama versions omit the opening <think> tag and only include </think>.
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>", 1)[1]
        return cleaned.strip()

    def generate(self, messages: list[ChatMessage]) -> str:
        expects_json = any("JSON Schema" in m.content for m in messages if m.role == "system")
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": self.think,
        }
        if expects_json:
            payload["format"] = "json"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}: {exc.reason}"
            ) from exc

        content = data.get("message", {}).get("content", "")
        if not self.think:
            content = self.strip_thinking(content)
        return content

