"""Speech-to-text provider adapters.

Supported providers (SOURYA_STT_PROVIDER):
* ``"browser"``  — uses browser's Web Speech API via Streamlit component (no server-side dependency)
* ``"google"``   — Google Cloud Speech-to-Text
* ``"whisper"``  — OpenAI Whisper API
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
class STTResult:
    """Result from a speech-to-text operation."""

    text: str
    language: str
    provider: str
    is_configured: bool
    error: str = ""


class BaseSTTProvider(ABC):
    """Abstract speech-to-text provider."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def is_configured(self) -> bool: ...

    @abstractmethod
    def transcribe(self, audio_data: bytes | None = None) -> STTResult:
        """Transcribe audio to text.

        For browser-based providers, *audio_data* may be ``None``
        (the browser handles capture and transcription).
        """


class NoneSTTProvider(BaseSTTProvider):
    """Fallback when no STT provider is configured."""

    @property
    def name(self) -> str:
        return "none"

    @property
    def is_configured(self) -> bool:
        return False

    def transcribe(self, audio_data: bytes | None = None) -> STTResult:
        return STTResult(
            text="",
            language="",
            provider="none",
            is_configured=False,
            error="Speech-to-text is not configured. Set SOURYA_STT_PROVIDER in your environment.",
        )


class BrowserSTTProvider(BaseSTTProvider):
    """Browser-based speech recognition via Web Speech API.

    This provider doesn't do server-side transcription — it relies on the
    browser's built-in speech recognition.  The Streamlit UI captures audio
    and returns the transcript via a JavaScript bridge.
    """

    def __init__(self, config: SpeechConfig) -> None:
        self._language = config.stt_language

    @property
    def name(self) -> str:
        return "browser"

    @property
    def is_configured(self) -> bool:
        return True

    def transcribe(self, audio_data: bytes | None = None) -> STTResult:
        # The actual transcription happens in the browser's Web Speech API.
        # This method is a placeholder — the Streamlit component handles it.
        return STTResult(
            text="",
            language=self._language,
            provider="browser",
            is_configured=True,
            error="Browser STT is handled by the frontend JavaScript component.",
        )


def create_stt_provider(config: SpeechConfig | None = None) -> BaseSTTProvider:
    """Factory: build the right STT provider from config."""
    if config is None:
        config = load_config().speech
    providers = {
        "browser": BrowserSTTProvider,
    }
    if not config.stt_configured:
        return NoneSTTProvider()
    provider_cls = providers.get(config.stt_provider.lower())
    if provider_cls is None:
        logger.warning("Unknown STT provider '%s'; falling back to none.", config.stt_provider)
        return NoneSTTProvider()
    return provider_cls(config)
