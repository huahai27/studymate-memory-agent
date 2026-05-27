import os
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI


class LLMClient:
    """Small OpenAI-compatible chat client.

    Works with providers that expose the OpenAI chat completions interface,
    including OpenAI, DeepSeek, Tongyi/Qwen-compatible gateways, and local
    OpenAI-compatible services.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv()
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
        self.model = model or os.getenv("OPENAI_MODEL", "deepseek-v4-flash")
        self.client = OpenAI(api_key=self.api_key or "EMPTY", base_url=self.base_url)

    def chat(self, messages: list[dict[str, Any]], temperature: float = 0.3) -> str:
        if not self.api_key or self.api_key == "your_deepseek_api_key_here":
            return "LLM API 调用失败：未配置 DEEPSEEK_API_KEY，请先在 .env 中填写 DeepSeek API Key。"
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            return content.strip() if content else ""
        except Exception as exc:  # Provider SDK errors vary by backend.
            return f"LLM API 调用失败：{exc}"
