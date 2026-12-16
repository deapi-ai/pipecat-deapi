#
# Copyright (c) 2026, deAPI Inc.
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""deAPI LLM service for Pipecat, built on deAPI's OpenAI-compatible API."""

from dataclasses import dataclass, field
from typing import Any, Literal

from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMInvocationParams
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.types import NOT_GIVEN, NotGiven, is_given

DEAPI_BASE_URL = "https://oai.deapi.ai/v1"
DEFAULT_MODEL = "qwen3.8-flash"

ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


@dataclass
class DeAPILLMSettings(BaseOpenAILLMService.Settings):
    """Settings for DeAPILLMService.

    Parameters:
        reasoning_effort: How much the model reasons before it answers. deAPI's
            chat models reason by default, and that pass runs before the first
            spoken token, so this service defaults to ``"none"`` (reasoning off)
            to keep a voice conversation responsive. Raise it for tasks that
            need working out. Not every model accepts every value:
            ``glm-5.3`` takes only ``"low"``, ``"high"`` and ``"max"``,
            ``glm-5.4``, ``minimax-m3.1-flash``, ``mimo-v2.6-flash`` and
            ``minimax-m4`` do not take ``"none"``, and ``gpt-6-luna`` does not
            take ``"minimal"``. An unsupported value is
            rejected by the API with the list of values the model supports.
            ``None`` leaves the choice to the model's own default.
    """

    reasoning_effort: ReasoningEffort | str | None | NotGiven = field(
        default_factory=lambda: NOT_GIVEN
    )


class DeAPILLMService(OpenAILLMService):
    """LLM service for the chat models deAPI serves at ``https://oai.deapi.ai/v1``.

    The endpoint follows the OpenAI Chat Completions contract (streaming, tool
    calling, image input), so this service extends ``OpenAILLMService`` and adds
    deAPI's defaults and the ``reasoning_effort`` setting. The list of models
    available to a key is returned by ``GET https://oai.deapi.ai/v1/models``.
    """

    Settings = DeAPILLMSettings
    _settings: Settings
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEAPI_BASE_URL,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the deAPI LLM service.

        Args:
            api_key: A deAPI API key (``sk-dp-...``).
            base_url: Base URL of deAPI's OpenAI-compatible API.
            settings: Runtime-updatable settings. Defaults to the model
                ``"qwen3.8-flash"`` with reasoning off.
            **kwargs: Additional keyword arguments passed to ``OpenAILLMService``.
        """
        default_settings = self.Settings(model=DEFAULT_MODEL, reasoning_effort="none")
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

    def build_chat_completion_params(
        self, params_from_context: OpenAILLMInvocationParams
    ) -> dict[str, Any]:
        """Build the parameters for a deAPI chat completion request.

        Args:
            params_from_context: Parameters derived from the LLM context:
                messages, tools and tool choice.

        Returns:
            Dictionary of parameters for the chat completion request.
        """
        params = super().build_chat_completion_params(params_from_context)

        reasoning_effort = self._settings.reasoning_effort
        if is_given(reasoning_effort) and reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort
        else:
            params.pop("reasoning_effort", None)

        return params
