#
# Copyright (c) 2026, deAPI Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""deAPI speech-to-text service for Pipecat, using deAPI's synchronous transcription API."""

from collections.abc import AsyncGenerator
from dataclasses import dataclass

import aiohttp
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TranscriptionFrame
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_stt

DEAPI_SYNC_TRANSCRIPTION_URL = "https://api.deapi.ai/api/v2/audio/transcriptions/sync"
DEFAULT_MODEL = "FluidSpeechPro"

# Speech end to final transcript, in seconds. Measured against the public endpoint
# with 3-4 second utterances in December 2026 (1.2-2.2 s); override for your deployment.
DEAPI_TTFS_P99 = 2.5


def _to_language(code: str | None) -> Language | None:
    """Return the Pipecat ``Language`` for a language code reported by deAPI."""
    if not code:
        return None
    try:
        return Language(code)
    except ValueError:
        return None


@dataclass
class DeAPISTTSettings(STTSettings):
    """Settings for DeAPISTTService.

    The synchronous endpoint detects the spoken language itself, so ``language``
    is unused and stays ``None``.
    """


class DeAPISTTService(SegmentedSTTService):
    """Speech-to-text service using deAPI's synchronous transcription endpoint.

    Each speech segment found by the pipeline's VAD is uploaded as a WAV file and
    the transcript comes back in the same response. The endpoint detects the language
    automatically and is billed per second of audio; a segment longer than the API's
    clip limit is refused with the API's message, pushed as an ``ErrorFrame``. One ``TranscriptionFrame`` is pushed per segment.
    """

    Settings = DeAPISTTSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEAPI_SYNC_TRANSCRIPTION_URL,
        aiohttp_session: aiohttp.ClientSession | None = None,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        ttfs_p99_latency: float | None = DEAPI_TTFS_P99,
        **kwargs,
    ):
        """Initialize the deAPI STT service.

        Args:
            api_key: A deAPI API key (``sk-dp-...``).
            base_url: URL of the synchronous transcription endpoint.
            aiohttp_session: Optional aiohttp session for the HTTP requests. If not
                provided, one is created and closed by the service.
            sample_rate: Audio sample rate in Hz. If not provided, uses the pipeline's rate.
            settings: Runtime-updatable settings. Defaults to the model ``"FluidSpeechPro"``.
            ttfs_p99_latency: P99 latency from speech end to final transcript, in seconds.
            **kwargs: Additional arguments passed to ``SegmentedSTTService``.
        """
        default_settings = self.Settings(model=DEFAULT_MODEL, language=None)
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            sample_rate=sample_rate,
            ttfs_p99_latency=ttfs_p99_latency,
            settings=default_settings,
            **kwargs,
        )

        if not api_key:
            raise ValueError("A deAPI API key is required")
        self._api_key = api_key
        self._base_url = base_url
        self._session: aiohttp.ClientSession | None = aiohttp_session
        self._owns_session = aiohttp_session is None

    def can_generate_metrics(self) -> bool:
        """Check if the service can generate processing metrics.

        Returns:
            True, as the deAPI STT service supports metrics generation.
        """
        return True

    async def cleanup(self):
        """Close the HTTP session at teardown, unless the caller provided it."""
        await super().cleanup()
        if self._owns_session and self._session:
            await self._session.close()
            self._session = None

    @traced_stt
    async def _handle_transcription(
        self, transcript: str, is_final: bool, language: str | None = None
    ):
        """Handle a transcription result with tracing."""
        await self.stop_processing_metrics()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        """Transcribe one speech segment with deAPI.

        Args:
            audio: The segment as WAV bytes (already converted by the base class).

        Yields:
            Frame: A ``TranscriptionFrame`` with the transcript, or an ``ErrorFrame``
            on failure. A segment without speech yields nothing.
        """
        try:
            await self.start_processing_metrics()

            if not self._session:
                self._session = aiohttp.ClientSession()

            form = aiohttp.FormData()
            form.add_field("model", str(self._settings.model))
            form.add_field("source_file", audio, filename="audio.wav", content_type="audio/wav")
            headers = {
                "Authorization": f"Bearer {self._api_key}",
                "Accept": "application/json",
            }

            async with self._session.post(self._base_url, data=form, headers=headers) as resp:
                if resp.status != 200:
                    error_text = await resp.text()
                    await self.stop_processing_metrics()
                    yield ErrorFrame(error=f"deAPI error ({resp.status}): {error_text}")
                    return
                response = await resp.json()

            data = response.get("data") or {}
            text = (data.get("transcription") or "").strip()
            if not text:
                # Silence or noise comes back as an empty transcript, not as an error.
                await self.stop_processing_metrics()
                return

            language = data.get("language")
            await self._handle_transcription(text, True, language)
            logger.debug(f"Transcription: [{text}]")
            yield TranscriptionFrame(
                text,
                self._user_id,
                time_now_iso8601(),
                _to_language(language),
                result=response,
            )

        except Exception as e:  # noqa: BLE001 - report any failure as a frame
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
