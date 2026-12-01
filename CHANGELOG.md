# Changelog

## 0.1.0

- `DeAPILLMService`: deAPI chat models through the OpenAI-compatible API, with a
  `reasoning_effort` setting that defaults to `"none"`.
- `DeAPISTTService`: speech-to-text on deAPI's synchronous transcription endpoint
  (`FluidSpeechPro`), one transcript per speech segment, automatic language detection.
- `DeAPITTSService`: text-to-speech on deAPI's speech endpoint (`Kokoro` by default), with
  `speed`, `instructions` and `language` settings.
