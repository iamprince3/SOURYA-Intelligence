"""Centralized configuration loaded from environment variables.

Every secret and tuneable parameter lives here so that modules never import
``os.environ`` directly.  Values are read once at import-time; restart the
process to pick up changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


def _env_float(key: str, default: float = 0.0) -> float:
    raw = _env(key)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(key: str, default: int = 0) -> int:
    raw = _env(key)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for the AI research / conversation LLM."""

    provider: str = field(default_factory=lambda: _env("SOURYA_LLM_PROVIDER", "none"))
    api_key: str = field(default_factory=lambda: _env("SOURYA_LLM_API_KEY"), repr=False)
    model: str = field(default_factory=lambda: _env("SOURYA_LLM_MODEL", "gemini-2.0-flash"))
    base_url: str = field(default_factory=lambda: _env("SOURYA_LLM_BASE_URL"))
    max_tokens: int = field(default_factory=lambda: _env_int("SOURYA_LLM_MAX_TOKENS", 2048))
    temperature: float = field(default_factory=lambda: _env_float("SOURYA_LLM_TEMPERATURE", 0.3))

    @property
    def is_configured(self) -> bool:
        return bool(self.provider and self.provider != "none" and self.api_key)


@dataclass(frozen=True)
class SpeechConfig:
    """Configuration for speech-to-text and text-to-speech providers."""

    stt_provider: str = field(default_factory=lambda: _env("SOURYA_STT_PROVIDER", "none"))
    stt_api_key: str = field(default_factory=lambda: _env("SOURYA_STT_API_KEY"), repr=False)
    stt_model: str = field(default_factory=lambda: _env("SOURYA_STT_MODEL"))
    stt_language: str = field(default_factory=lambda: _env("SOURYA_STT_LANGUAGE", "hi-IN"))

    tts_provider: str = field(default_factory=lambda: _env("SOURYA_TTS_PROVIDER", "none"))
    tts_api_key: str = field(default_factory=lambda: _env("SOURYA_TTS_API_KEY"), repr=False)
    tts_model: str = field(default_factory=lambda: _env("SOURYA_TTS_MODEL"))
    tts_language: str = field(default_factory=lambda: _env("SOURYA_TTS_LANGUAGE", "hi-IN"))

    @property
    def stt_configured(self) -> bool:
        return bool(self.stt_provider and self.stt_provider != "none")

    @property
    def tts_configured(self) -> bool:
        return bool(self.tts_provider and self.tts_provider != "none")


@dataclass(frozen=True)
class TradingConfig:
    """Paper-trading defaults."""

    default_cash: float = field(default_factory=lambda: _env_float("SOURYA_DEFAULT_CASH", 100_000.0))
    max_order_fraction: float = field(default_factory=lambda: _env_float("SOURYA_MAX_ORDER_FRAC", 0.10))
    max_position_fraction: float = field(default_factory=lambda: _env_float("SOURYA_MAX_POSITION_FRAC", 0.25))
    max_fee_fraction: float = field(default_factory=lambda: _env_float("SOURYA_MAX_FEE_FRAC", 0.01))


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration aggregate."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    speech: SpeechConfig = field(default_factory=SpeechConfig)
    trading: TradingConfig = field(default_factory=TradingConfig)
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "cache" / "sourya.db")
    log_level: str = field(default_factory=lambda: _env("SOURYA_LOG_LEVEL", "INFO"))


def load_config() -> AppConfig:
    """Create an ``AppConfig`` from current environment variables."""
    return AppConfig()
