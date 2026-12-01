"""Tests for the deAPI Pipecat services.

The live tests call the real API and run only when DEAPI_API_KEY is set. The clip used for
speech-to-text is tests/hello.wav ("Hello, this is a short test of text to speech.").
"""

import os
from pathlib import Path

import pytest
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame, TTSAudioRawFrame
from pipecat.transcriptions.language import Language

from pipecat_deapi import DeAPILLMService, DeAPISTTService, DeAPITTSService
from pipecat_deapi.stt import _to_language

KEY = os.environ.get("DEAPI_API_KEY")
live = pytest.mark.skipif(not KEY, reason="DEAPI_API_KEY not set")
CLIP = Path(__file__).parent / "hello.wav"


def _params(llm: DeAPILLMService) -> dict:
    return llm.build_chat_completion_params(
        OpenAILLMInvocationParams(
            messages=[{"role": "user", "content": "Hi"}], tools=[], tool_choice="auto"
        )
    )


def test_llm_defaults_point_at_deapi_with_reasoning_off():
    llm = DeAPILLMService(api_key="sk-dp-test")
    assert str(llm._client.base_url).rstrip("/") == "https://oai.deapi.ai/v1"
    params = _params(llm)
    assert params["model"] == "qwen3.8-flash"
    assert params["reasoning_effort"] == "none"


def test_llm_settings_override_model_and_reasoning():
    llm = DeAPILLMService(
        api_key="sk-dp-test",
        settings=DeAPILLMService.Settings(model="glm-5.3", reasoning_effort="low"),
    )
    params = _params(llm)
    assert params["model"] == "glm-5.3"
    assert params["reasoning_effort"] == "low"


def test_llm_reasoning_none_setting_leaves_the_model_default():
    llm = DeAPILLMService(
        api_key="sk-dp-test", settings=DeAPILLMService.Settings(reasoning_effort=None)
    )
    assert "reasoning_effort" not in _params(llm)


def test_stt_defaults_and_key_check():
    stt = DeAPISTTService(api_key="sk-dp-test")
    assert stt._settings.model == "FluidSpeechPro"
    assert stt._base_url.endswith("/api/v2/audio/transcriptions/sync")
    with pytest.raises(ValueError):
        DeAPISTTService(api_key="")


def test_language_mapping():
    assert _to_language("en") == Language.EN
    assert _to_language(None) is None
    assert _to_language("not-a-language") is None


@live
async def test_live_llm_streams_an_answer():
    from openai import AsyncOpenAI

    llm = DeAPILLMService(api_key=KEY)
    params = _params(llm)
    params["messages"] = [{"role": "user", "content": "Reply with the single word OK."}]
    params.pop("tools", None)
    params.pop("tool_choice", None)
    client = AsyncOpenAI(api_key=KEY, base_url="https://oai.deapi.ai/v1")
    text = ""
    async for chunk in await client.chat.completions.create(**params):
        if chunk.choices and chunk.choices[0].delta.content:
            text += chunk.choices[0].delta.content
    assert "OK" in text.upper()


@live
async def test_live_stt_transcribes_a_clip():
    stt = DeAPISTTService(api_key=KEY)
    frames = [frame async for frame in stt.run_stt(CLIP.read_bytes())]
    await stt.cleanup()
    assert not [f for f in frames if isinstance(f, ErrorFrame)], frames
    (frame,) = [f for f in frames if isinstance(f, TranscriptionFrame)]
    assert "short test" in frame.text.lower()
    assert frame.language == Language.EN


@live
async def test_live_stt_reports_api_errors():
    stt = DeAPISTTService(api_key="sk-dp-0-invalid")
    frames = [frame async for frame in stt.run_stt(CLIP.read_bytes())]
    await stt.cleanup()
    assert len(frames) == 1 and isinstance(frames[0], ErrorFrame)
    assert "deAPI error (401)" in frames[0].error


def test_tts_payload_carries_only_what_is_set():
    tts = DeAPITTSService(api_key="sk-dp-test")
    assert tts._payload("Hi") == {
        "model": "Kokoro",
        "voice": "af_nova",
        "input": "Hi",
        "response_format": "mp3",
    }
    tts = DeAPITTSService(
        api_key="sk-dp-test",
        settings=DeAPITTSService.Settings(
            model="Qwen3_TTS_12Hz_1_7B_VoiceDesign", instructions="a calm narrator", speed=1.0
        ),
    )
    payload = tts._payload("Hi")
    assert payload["instructions"] == "a calm narrator"
    assert payload["speed"] == 1.0
    with pytest.raises(ValueError):
        DeAPITTSService(api_key="")


@live
async def test_live_tts_returns_pcm_audio():
    tts = DeAPITTSService(api_key=KEY)
    tts._refresh_audio_context = lambda context_id: None  # no pipeline in this test
    frames = [frame async for frame in tts.run_tts("Hello from deAPI.", "test-context")]
    await tts.cleanup()
    assert not [f for f in frames if isinstance(f, ErrorFrame)], frames
    audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    seconds = sum(len(f.audio) for f in audio) / 2 / audio[0].sample_rate
    assert audio[0].sample_rate == 24000 and audio[0].num_channels == 1
    assert 0.5 < seconds < 10


@live
async def test_live_tts_reports_api_errors():
    tts = DeAPITTSService(api_key=KEY, settings=DeAPITTSService.Settings(voice="no-such-voice"))
    tts._refresh_audio_context = lambda context_id: None
    frames = [frame async for frame in tts.run_tts("Hello.", "test-context")]
    await tts.cleanup()
    assert len(frames) == 1 and isinstance(frames[0], ErrorFrame)
    assert "deAPI error (4" in frames[0].error
