# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

from typing import Literal

from pydantic import BaseModel, ConfigDict

OpenaiRealtimeApiVoice = Literal[
    "alloy",
    "ash",
    "ballad",
    "cedar",
    "coral",
    "echo",
    "marin",
    "sage",
    "shimmer",
    "verse",
]


class OpenAIRealtimeAPIConversationEngineConfig(BaseModel):
    type: Literal["openai-realtime"] = "openai-realtime"
    client_secret: str | None = None

    model_config = ConfigDict(title="OpenAIRealtimeAPICEConfig")


class CartesiaConversationEngineConfig(BaseModel):
    type: Literal["cartesia"] = "cartesia"
    access_token: str
    agent_id: str

    model_config = ConfigDict(title="CartesiaCEConfig")


class SttEngineConfig(BaseModel):
    base_url: str
    model: str
    api_key: str | None = None
    language: str | None = None


class LlmEngineConfig(BaseModel):
    base_url: str
    model: str
    api_key: str | None = None
    system_prompt: str = ""


class TtsEngineConfig(BaseModel):
    base_url: str
    api_key: str | None = None
    voice: str | None = None
    instruct: str | None = None
    ref_audio_path: str | None = None
    ref_text: str | None = None
    language: str | None = None
    speed: float = 1.0


class PipelineConversationEngineConfig(BaseModel):
    """Decoupled STT -> LLM -> TTS pipeline, used in place of a combined
    realtime streaming model when one isn't available or a specific
    provider (e.g. a self-hosted TTS with voice design/cloning) is wanted."""

    type: Literal["pipeline"] = "pipeline"
    stt: SttEngineConfig
    llm: LlmEngineConfig
    tts: TtsEngineConfig

    model_config = ConfigDict(title="PipelineCEConfig")


class ExternalAgentConversationEngineConfig(BaseModel):
    """No STT/LLM/TTS of our own: waits for an authenticated external agent
    process (its own STT/LLM/TTS already handled elsewhere) to connect over
    `/agent/audio` and drive the avatar directly with pre-synthesized audio."""

    type: Literal["external_agent"] = "external_agent"

    model_config = ConfigDict(title="ExternalAgentCEConfig")


ConversationEngineConfig = (
    OpenAIRealtimeAPIConversationEngineConfig
    | CartesiaConversationEngineConfig
    | PipelineConversationEngineConfig
    | ExternalAgentConversationEngineConfig
)
