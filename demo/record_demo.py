#
# Copyright (c) 2026, deAPI Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Record a real conversation with a Pipecat voice agent that runs entirely on deAPI.

There is no microphone and no speaker. A scripted "user" speaks lines that were synthesized
ahead of time (also with deAPI), streamed into the pipeline in real time; the bot's audio is
"played" in real time into a recording. Everything between the two is the real pipeline:
VAD, DeAPISTTService, DeAPILLMService (with a function call) and DeAPITTSService, including an
interruption. Nothing is cut or sped up.

Outputs, in demo/out/: conversation.wav (both voices on one timeline) and events.json
(what was heard and said, with timestamps), which render_video.py turns into the demo video.

    DEAPI_API_KEY=sk-dp-... python demo/record_demo.py
"""

import asyncio
import json
import os
import time
import wave
from pathlib import Path

import aiohttp
import numpy as np
from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    StartFrame,
    TranscriptionFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from pipecat_deapi import DeAPILLMService, DeAPISTTService, DeAPITTSService
from pipecat_deapi.tts import decode_mp3

OUT = Path(__file__).parent / "out"
IN_RATE = 16000
OUT_RATE = 24000
USER_VOICE = "am_onyx"
BOT_VOICE = "af_nova"

USER_LINES = {
    "weather": "Hi there! What is the weather like in Warsaw today?",
    "story": "Nice. Now tell me a long story about a dragon who learns to paint.",
    "interrupt": "Sorry, stop. Just tell me, what is two plus two?",
}


class Clock:
    """Seconds since the recording started."""

    def __init__(self):
        self.t0 = time.monotonic()

    def now(self) -> float:
        return time.monotonic() - self.t0


class ScriptedInput(BaseInputTransport):
    """An input transport whose "microphone" plays queued clips, and silence in between."""

    def __init__(self, params: TransportParams, clock: Clock):
        super().__init__(params)
        self._clock = clock
        self._pending = b""
        self._task = None
        self.heard: list[tuple[float, bytes]] = []

    def say(self, pcm: bytes):
        self._pending += pcm

    @property
    def speaking(self) -> bool:
        return bool(self._pending)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)
        self._task = self.create_task(self._stream())

    async def cleanup(self):
        await super().cleanup()
        if self._task:
            await self.cancel_task(self._task)
            self._task = None

    async def _stream(self):
        chunk = int(IN_RATE * 0.02) * 2  # 20 ms
        next_at = time.monotonic()
        while True:
            if self._pending:
                audio, self._pending = self._pending[:chunk], self._pending[chunk:]
                audio = audio.ljust(chunk, b"\x00")
                self.heard.append((self._clock.now(), audio))
            else:
                audio = b"\x00" * chunk
            await self.push_audio_frame(
                InputAudioRawFrame(audio=audio, sample_rate=IN_RATE, num_channels=1)
            )
            next_at += 0.02
            await asyncio.sleep(max(0.0, next_at - time.monotonic()))


class RecordingOutput(BaseOutputTransport):
    """An output transport whose "speaker" is a recording, written at real-time pace."""

    def __init__(self, params: TransportParams, clock: Clock):
        super().__init__(params)
        self._clock = clock
        self.played: list[tuple[float, bytes]] = []
        self.last_audio_at = -1.0

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        if any(frame.audio):
            now = self._clock.now()
            self.played.append((now, frame.audio))
            self.last_audio_at = now
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate)
        return True

    def speaking(self) -> bool:
        return self._clock.now() - self.last_audio_at < 0.4


class Tap(FrameProcessor):
    """Note what passes by: transcripts, the bot's spoken sentences and interruptions."""

    def __init__(self, clock: Clock, events: list):
        super().__init__()
        self._clock = clock
        self._events = events

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame):
            self._events.append({"t": self._clock.now(), "kind": "heard", "text": frame.text})
        elif isinstance(frame, TTSTextFrame):
            self._events.append({"t": self._clock.now(), "kind": "bot_word", "text": frame.text})
        elif isinstance(frame, InterruptionFrame):
            self._events.append({"t": self._clock.now(), "kind": "interruption"})
        await self.push_frame(frame, direction)


def resample(pcm: bytes, source: int, target: int) -> bytes:
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    positions = np.arange(0, len(samples), source / target)
    return np.interp(positions, np.arange(len(samples)), samples).astype(np.int16).tobytes()


async def synthesize_user_lines(key: str) -> dict[str, bytes]:
    """The user's side of the conversation, as 16 kHz PCM, made with deAPI text-to-speech."""
    clips = {}
    async with aiohttp.ClientSession() as session:
        for name, text in USER_LINES.items():
            async with session.post(
                "https://oai.deapi.ai/v1/audio/speech",
                json={
                    "model": "Kokoro",
                    "voice": USER_VOICE,
                    "input": text,
                    "response_format": "mp3",
                },
                headers={"Authorization": f"Bearer {key}"},
            ) as resp:
                resp.raise_for_status()
                pcm, rate = decode_mp3(await resp.read())
            clips[name] = resample(pcm, rate, IN_RATE)
            logger.info(f"user line '{name}': {len(clips[name]) / 2 / IN_RATE:.1f} s")
    return clips


def write_timeline(path: Path, tracks: list[tuple[int, list[tuple[float, bytes]]]], length: float):
    """Mix timestamped chunks from several tracks into one mono WAV at OUT_RATE."""
    mix = np.zeros(int(length * OUT_RATE) + OUT_RATE, dtype=np.float32)
    for rate, chunks in tracks:
        cursor = 0
        for at, audio in chunks:
            if rate != OUT_RATE:
                audio = resample(audio, rate, OUT_RATE)
            samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32)
            # Keep chunks of one utterance contiguous: small scheduling jitter must not
            # open gaps or overlaps inside a sentence.
            start = int(at * OUT_RATE)
            if abs(start - cursor) < OUT_RATE * 0.08:
                start = cursor
            end = min(start + len(samples), len(mix))
            mix[start:end] += samples[: end - start]
            cursor = end
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(OUT_RATE)
        w.writeframes(np.clip(mix, -32768, 32767).astype(np.int16).tobytes())


async def main():
    key = os.environ["DEAPI_API_KEY"]
    OUT.mkdir(exist_ok=True)
    clips = await synthesize_user_lines(key)

    clock = Clock()
    events: list = []
    params = TransportParams(
        audio_in_enabled=True,
        audio_out_enabled=True,
        audio_in_sample_rate=IN_RATE,
        audio_out_sample_rate=OUT_RATE,
    )
    mic = ScriptedInput(params, clock)
    speaker = RecordingOutput(params, clock)

    async def get_current_weather(params: FunctionCallParams, location: str):
        """Get the current weather.

        Args:
            location: The city, e.g. "Warsaw".
        """
        events.append(
            {"t": clock.now(), "kind": "function", "text": f'get_current_weather("{location}")'}
        )
        await params.result_callback({"conditions": "sunny", "temperature_c": 21})

    stt = DeAPISTTService(api_key=key)
    llm = DeAPILLMService(
        api_key=key,
        settings=DeAPILLMService.Settings(
            model="qwen3.8-flash",
            system_instruction=(
                "You are a friendly assistant in a voice conversation. Your answers are spoken "
                "aloud, so use plain sentences with no formatting. For any question about the "
                "weather, call the get_current_weather function. Answer questions in one short "
                "sentence. Only when asked for a story, tell one of about eight sentences."
            ),
        ),
    )
    tts = DeAPITTSService(api_key=key, settings=DeAPITTSService.Settings(voice=BOT_VOICE))

    context = LLMContext(tools=[get_current_weather])
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer())
    )

    pipeline = Pipeline(
        [
            mic,
            stt,
            Tap(clock, events),
            user_aggregator,
            llm,
            tts,
            Tap(clock, events),
            speaker,
            assistant_aggregator,
        ]
    )
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)

    async def user_says(name: str):
        events.append({"t": clock.now(), "kind": "user", "text": USER_LINES[name]})
        mic.say(clips[name])
        while mic.speaking:
            await asyncio.sleep(0.05)
        events.append({"t": clock.now(), "kind": "user_end"})

    async def bot_starts(timeout: float = 40.0):
        since = speaker.last_audio_at
        deadline = clock.now() + timeout
        while speaker.last_audio_at == since and clock.now() < deadline:
            await asyncio.sleep(0.05)

    async def bot_finishes(quiet: float = 1.5, timeout: float = 90.0):
        deadline = clock.now() + timeout
        while clock.now() - speaker.last_audio_at < quiet and clock.now() < deadline:
            await asyncio.sleep(0.05)

    async def script():
        await asyncio.sleep(1.5)
        await user_says("weather")
        await bot_starts()
        await bot_finishes()

        await user_says("story")
        await bot_starts()
        await asyncio.sleep(4.0)  # let the story run for a moment, then talk over it
        await user_says("interrupt")
        await bot_starts()
        await bot_finishes()

        await asyncio.sleep(1.0)
        await worker.queue_frames([EndFrame()])

    await asyncio.gather(runner.run(), script())

    length = clock.now()
    write_timeline(
        OUT / "conversation.wav", [(IN_RATE, mic.heard), (OUT_RATE, speaker.played)], length
    )
    bot_chunks = [
        {"t": round(t, 3), "d": round(len(a) / 2 / OUT_RATE, 3)} for t, a in speaker.played
    ]
    (OUT / "events.json").write_text(
        json.dumps({"length": length, "events": events, "bot_audio": bot_chunks}, indent=1),
        encoding="utf-8",
    )
    logger.info(f"recorded {length:.1f} s -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
