import json
import re
from pathlib import Path
from typing import Any

from config import PROMPTS_DIR
from llm.api_client import LLMClient


DEFAULT_RESULT = {
    "should_write_memory": False,
    "memory_type": "none",
    "content": "",
    "confidence": 0.0,
}


class MemoryExtractor:
    """Extracts durable user memories from a single user message."""

    KEYWORDS = [
        "我喜欢",
        "我不喜欢",
        "以后",
        "希望你",
        "我正在",
        "我最近",
        "我加入",
        "我不太会",
        "我总是搞混",
        "我想",
    ]

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        prompt_path: str | Path = PROMPTS_DIR / "memory_extract_prompt.txt",
    ) -> None:
        self.llm_client = llm_client or LLMClient()
        self.prompt_path = Path(prompt_path)

    def extract(self, message: str) -> dict[str, Any]:
        prompt = self._load_prompt().format(user_message=message)
        raw = self.llm_client.chat(
            [
                {"role": "system", "content": "你只输出合法 JSON，不要输出解释。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        parsed = self._parse_json(raw)
        if parsed:
            return self._normalize(parsed)
        return self._rule_fallback(message)

    def _load_prompt(self) -> str:
        try:
            return self.prompt_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "{user_message}"

    def _parse_json(self, raw: str) -> dict[str, Any] | None:
        if not raw or raw.startswith("LLM API 调用失败"):
            return None
        cleaned = raw.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S)
        if fence:
            cleaned = fence.group(1).strip()
        try:
            data = json.loads(cleaned)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.S)
            if not match:
                return None
            try:
                data = json.loads(match.group(0))
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                return None

    def _normalize(self, data: dict[str, Any]) -> dict[str, Any]:
        memory_type = str(data.get("memory_type", "none")).strip()
        if memory_type not in {"preference", "goal", "weakness", "event", "constraint", "none"}:
            memory_type = "none"
        content = str(data.get("content", "")).strip()
        should_write = bool(data.get("should_write_memory")) and memory_type != "none" and bool(content)
        try:
            confidence = float(data.get("confidence", 0.8))
        except (TypeError, ValueError):
            confidence = 0.8
        return {
            "should_write_memory": should_write,
            "memory_type": memory_type if should_write else "none",
            "content": content if should_write else "",
            "confidence": max(0.0, min(confidence, 1.0)),
        }

    def _rule_fallback(self, message: str) -> dict[str, Any]:
        if not any(keyword in message for keyword in self.KEYWORDS):
            return dict(DEFAULT_RESULT)
        memory_type = "event"
        if any(k in message for k in ("我喜欢", "我不喜欢", "希望你")):
            memory_type = "preference"
        elif any(k in message for k in ("我想", "以后", "目标")):
            memory_type = "goal"
        elif any(k in message for k in ("我不太会", "我总是搞混", "薄弱", "不会")):
            memory_type = "weakness"
        elif any(k in message for k in ("不要", "必须", "只能")):
            memory_type = "constraint"
        return {
            "should_write_memory": True,
            "memory_type": memory_type,
            "content": message.strip(),
            "confidence": 0.65,
        }
