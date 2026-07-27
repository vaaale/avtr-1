# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Thin wrapper over an OpenAI-compatible chat-completions endpoint.

Uses the standard `openai` SDK pointed at an arbitrary `base_url`, so it works
against any self-hosted OpenAI-compatible server (vLLM, llama.cpp server,
LM Studio, ...) as well as OpenAI itself. No `EventBus` dependency, so this is
reusable outside the live-avatar pipeline.
"""

from collections.abc import AsyncIterator

import attrs
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam


@attrs.define
class LlmClient:
    base_url: str
    model: str
    api_key: str | None = None
    _client: AsyncOpenAI = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        self._client = AsyncOpenAI(
            base_url=self.base_url.rstrip("/"), api_key=self.api_key or "not-needed"
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def stream_reply(
        self, messages: list[ChatCompletionMessageParam]
    ) -> AsyncIterator[str]:
        """Yield text deltas from a streaming chat-completion."""
        stream = await self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
        )
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
