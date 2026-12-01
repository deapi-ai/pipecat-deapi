#
# Copyright (c) 2026, deAPI Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""deAPI text-to-speech service for Pipecat, using deAPI's OpenAI-compatible speech API."""

import asyncio
import io
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

import aiohttp
import soundfile as sf
from loguru import logger
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.tracing.service_decorators import traced_tts
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

DEAPI_SPEECH_URL = "https://oai.deapi.ai/v1/audio/speech"
DEFAULT_MODEL = "Kokoro"
DEFAULT_VOICE = "af_nova"


def decode_mp3(data: bytes) -> tuple[bytes, int]:
    """Decode an MP3 file into 16-bit mono PCM.

    Args:
        data: The MP3 file as bytes.

    Returns:
        The PCM samples and their sample rate in Hz.
    """
    samples, sample_rate = sf.read(io.BytesIO(data), dtype="int16", always_2d=True)
    return samples[:, 0].tobytes(), sample_rate


@dataclass
class DeAPITTSSettings(TTSSettings):
    """Settings for DeAPITTSService.

    Parameters:
        speed: Speech speed multiplier. The accepted range depends on the model;
            the API rejects a value outside it. ``None`` leaves it to the model.
        instructions: A description of the voice, for the voice-design model
            (``Qwen3_TTS_12Hz_1_7B_VoiceDesign``) only. Other models reject it.
    """

    speed: float | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)
    instructions: str | None | NotGiven = field(default_factory=lambda: NOT_GIVEN)


class DeAPITTSService(TTSService):
    """Text-to-speech service using deAPI's ``/v1/audio/speech`` endpoint.

    Each sentence is synthesized as one complete MP3 file, which the service decodes
    to PCM and pushes as audio frames.

    Voices belong to the model. ``Kokoro`` has named voices such as ``af_nova``
    (the prefix selects the language) and also accepts the OpenAI voice names.
    """

    Settings = DeAPITTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEAPI_SPEECH_URL,
        aiohttp_session: aiohttp.ClientSession | None = None,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the deAPI TTS service.

        Args:
            api_key: A deAPI API key (``sk-dp-...``).
            base_url: URL of the speech endpoint.
            aiohttp_session: Optional aiohttp session for the HTTP requests. If not
                provided, one is created and closed by the service.
            sample_rate: Output sample rate in Hz. If not provided, uses the pipeline's rate.
            settings: Runtime-updatable settings. Defaults to the model ``"Kokoro"``
                with the voice ``"af_nova"``.
            **kwargs: Additional arguments passed to ``TTSService``.
        """
        default_settings = self.Settings(
            model=DEFAULT_MODEL,
            voice=DEFAULT_VOICE,
            language=None,
            speed=None,
            instructions=None,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            pause_frame_processing=True,
            push_start_frame=True,
            push_stop_frames=True,
            sample_rate=sample_rate,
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
        """Check if this service can generate processing metrics.

        Returns:
            True, as the deAPI TTS service supports metrics generation.
        """
        return True

    async def cleanup(self):
        """Close the HTTP session at teardown, unless the caller provided it."""
        await super().cleanup()
        if self._owns_session and self._session:
            await self._session.close()
            self._session = None

    def _payload(self, text: str) -> dict:
        payload: dict = {
            "model": self._settings.model,
            "voice": self._settings.voice,
            "input": text,
            "response_format": "mp3",
        }
        for name in ("speed", "instructions", "language"):
            value = getattr(self._settings, name)
            if is_given(value) and value is not None:
                payload[name] = str(value) if name == "language" else value
        return payload

    async def _request_speech(self, text: str) -> tuple[int, bytes]:
        """Request the speech for a text and return the HTTP status and the response body."""
        if not self._session:
            self._session = aiohttp.ClientSession()
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with self._session.post(
            self._base_url, json=self._payload(text), headers=headers
        ) as resp:
            return resp.status, await resp.read()

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Generate speech from text with deAPI.

        Args:
            text: The text to synthesize.
            context_id: The context ID for tracking audio frames.

        Yields:
            Frame: Audio frames with the synthesized speech, or an ``ErrorFrame``.
        """
        logger.debug(f"{self}: Generating TTS [{text}]")
        try:
            request = asyncio.ensure_future(self._request_speech(text))
            try:
                # The reply is one complete file; keep the audio context open until it arrives.
                while True:
                    done, _ = await asyncio.wait({request}, timeout=1.0)
                    if done:
                        break
                    self._refresh_audio_context(context_id)
            except asyncio.CancelledError:
                request.cancel()
                raise
            status, data = request.result()

            if status != 200:
                yield ErrorFrame(error=f"deAPI error ({status}): {data.decode(errors='replace')}")
                return

            await self.stop_ttfb_metrics()
            await self.start_tts_usage_metrics(text)

            pcm, source_rate = decode_mp3(data)

            # About 100 ms per frame, so an interruption can cut playback promptly. The
            # base class resamples to the pipeline's rate when the two differ.
            chunk_size = int(source_rate * 0.1) * 2
            for start in range(0, len(pcm), chunk_size):
                yield TTSAudioRawFrame(
                    pcm[start : start + chunk_size], source_rate, 1, context_id=context_id
                )

        except Exception as e:  # noqa: BLE001 - report any failure as a frame
            yield ErrorFrame(error=f"Unknown error occurred: {e}")
