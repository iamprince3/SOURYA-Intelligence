"""Configurable LLM service layer.

Supported providers (via SOURYA_LLM_PROVIDER env var):

* ``"google"``  — Google Generative AI (``google-generativeai`` package)
* ``"openai"``  — OpenAI-compatible API (also works with local servers)
* ``"none"``    — returns a helpful "not configured" message

The service receives *structured* market data and instructions.  It is the
caller's responsibility to clearly label data as verified, calculated, or
unavailable before sending it to the LLM.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .config import LLMConfig, load_config

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are SOURYA, an AI-powered financial research assistant.

RULES:
1. Always base your analysis on the structured market data provided.
2. Clearly distinguish verified data, calculated indicators, and your interpretations.
3. If information is unavailable, say so — never invent financial facts or prices.
4. You are a research tool, NOT investment advice. Remind the user of this.
5. Support both Hindi and English. Match the user's language.
6. Be concise but thorough. Explain technical terms when used.
7. Never promise profits or guaranteed outcomes.
8. Include the data timestamp / freshness whenever presenting numbers.
"""


@dataclass(frozen=True)
class LLMResponse:
    """Response from the LLM service."""

    text: str
    provider: str
    model: str
    configured: bool


class BaseLLMProvider(ABC):
    """Abstract base for LLM provider adapters."""

    @abstractmethod
    def generate(self, user_prompt: str, context: str = "") -> LLMResponse:
        """Generate a response given a user prompt and optional structured context."""


class NoneLLMProvider(BaseLLMProvider):
    """Fallback when no LLM is configured."""

    def generate(self, user_prompt: str, context: str = "") -> LLMResponse:
        return LLMResponse(
            text=(
                "LLM provider is not configured. Set SOURYA_LLM_PROVIDER and "
                "SOURYA_LLM_API_KEY in your environment or .env file.\n\n"
                "Supported providers: google, openai"
            ),
            provider="none",
            model="none",
            configured=False,
        )


class GoogleLLMProvider(BaseLLMProvider):
    """Google Generative AI provider."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    def generate(self, user_prompt: str, context: str = "") -> LLMResponse:
        try:
            import google.generativeai as genai  # type: ignore[import-untyped]
        except ImportError:
            return LLMResponse(
                text="google-generativeai package is not installed. Run: uv add google-generativeai",
                provider="google",
                model=self._config.model,
                configured=False,
            )
        try:
            genai.configure(api_key=self._config.api_key)
            model = genai.GenerativeModel(
                model_name=self._config.model,
                system_instruction=SYSTEM_PROMPT,
            )
            full_prompt = f"{context}\n\n---\nUser query: {user_prompt}" if context else user_prompt
            response = model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    max_output_tokens=self._config.max_tokens,
                    temperature=self._config.temperature,
                ),
            )
            text = response.text if response.text else "No response generated."
            return LLMResponse(text=text, provider="google", model=self._config.model, configured=True)
        except Exception as exc:
            logger.exception("Google LLM error")
            return LLMResponse(
                text=f"LLM error: {exc}",
                provider="google",
                model=self._config.model,
                configured=True,
            )


class OpenAILLMProvider(BaseLLMProvider):
    """OpenAI-compatible API provider (also works with local servers like Ollama)."""

    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    def generate(self, user_prompt: str, context: str = "") -> LLMResponse:
        try:
            from openai import OpenAI  # type: ignore[import-untyped]
        except ImportError:
            return LLMResponse(
                text="openai package is not installed. Run: uv add openai",
                provider="openai",
                model=self._config.model,
                configured=False,
            )
        try:
            kwargs: dict = {"api_key": self._config.api_key}
            if self._config.base_url:
                kwargs["base_url"] = self._config.base_url
            client = OpenAI(**kwargs)
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            if context:
                messages.append({"role": "system", "content": f"Structured market data:\n{context}"})
            messages.append({"role": "user", "content": user_prompt})
            response = client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                max_tokens=self._config.max_tokens,
                temperature=self._config.temperature,
            )
            text = response.choices[0].message.content or "No response generated."
            return LLMResponse(text=text, provider="openai", model=self._config.model, configured=True)
        except Exception as exc:
            logger.exception("OpenAI LLM error")
            return LLMResponse(
                text=f"LLM error: {exc}",
                provider="openai",
                model=self._config.model,
                configured=True,
            )


_PROVIDERS: dict[str, type[BaseLLMProvider]] = {
    "google": GoogleLLMProvider,
    "openai": OpenAILLMProvider,
}


def create_llm_provider(config: LLMConfig | None = None) -> BaseLLMProvider:
    """Factory: build the right provider from config."""
    if config is None:
        config = load_config().llm
    if not config.is_configured:
        return NoneLLMProvider()
    provider_cls = _PROVIDERS.get(config.provider.lower())
    if provider_cls is None:
        logger.warning("Unknown LLM provider '%s'; falling back to none.", config.provider)
        return NoneLLMProvider()
    return provider_cls(config)
