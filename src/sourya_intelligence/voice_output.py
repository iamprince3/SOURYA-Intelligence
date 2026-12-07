"""Text-to-speech provider adapters.

Supported providers (SOURYA_TTS_PROVIDER):
* ``"browser"``  — uses browser's Web Speech Synthesis API
* ``"none"``     — explicitly disabled

The architecture allows adding new providers without modifying callers.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .config import SpeechConfig, load_config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TTSResult:
    """Result from a text-to-speech operation."""

    audio_data: bytes | None
    provider: str
    is_configured: bool
    use_browser_tts: bool  # If True, the frontend should use Web Speech API
    error: str = ""


class BaseTTSProvider(ABC):
    """Abstract text-to-speech provider."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def is_configured(self) -> bool: ...

    @abstractmethod
    def synthesize(self, text: str, language: str = "en-IN") -> TTSResult:
        """Convert text to speech."""


class NoneTTSProvider(BaseTTSProvider):
    """Fallback when no TTS provider is configured."""

    @property
    def name(self) -> str:
        return "none"

    @property
    def is_configured(self) -> bool:
        return False

    def synthesize(self, text: str, language: str = "en-IN") -> TTSResult:
        return TTSResult(
            audio_data=None,
            provider="none",
            is_configured=False,
            use_browser_tts=False,
            error="Text-to-speech is not configured. Set SOURYA_TTS_PROVIDER in your environment.",
        )


class BrowserTTSProvider(BaseTTSProvider):
    """Browser-based speech synthesis via Web Speech API.

    Generates no server-side audio — the Streamlit frontend uses
    JavaScript's ``speechSynthesis.speak()`` directly.
    """

    def __init__(self, config: SpeechConfig) -> None:
        self._language = config.tts_language

    @property
    def name(self) -> str:
        return "browser"

    @property
    def is_configured(self) -> bool:
        return True

    def synthesize(self, text: str, language: str = "en-IN") -> TTSResult:
        return TTSResult(
            audio_data=None,
            provider="browser",
            is_configured=True,
            use_browser_tts=True,
        )


def create_tts_provider(config: SpeechConfig | None = None) -> BaseTTSProvider:
    """Factory: build the right TTS provider from config."""
    if config is None:
        config = load_config().speech
    providers = {
        "browser": BrowserTTSProvider,
    }
    if not config.tts_configured:
        return NoneTTSProvider()
    provider_cls = providers.get(config.tts_provider.lower())
    if provider_cls is None:
        logger.warning("Unknown TTS provider '%s'; falling back to none.", config.tts_provider)
        return NoneTTSProvider()
    return provider_cls(config)
