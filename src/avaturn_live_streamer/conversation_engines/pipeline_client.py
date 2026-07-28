# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Decoupled STT -> LLM -> TTS conversation engine.

Unlike `RealtimeApiClient` / `CartesiaApiClient`, none of the three backends
here is a combined streaming model, and neither the STT nor the TTS backend
speaks a live/streaming *input* protocol (Speaches transcribes a whole
uploaded file; OmniVoiceTTS's streaming endpoints stream *output* bytes but
still take a whole request's text upfront). So this engine is turn-based:

1. Accumulate mic frames (`vad.TurnAccumulator`) until a silence hangover
   marks the end of an utterance.
2. Transcribe the utterance (`clients.stt_client.SttClient`).
3. Stream an LLM reply (`clients.llm_client.LlmClient`) and split it into
   sentences as tokens arrive (`sentence_splitter.SentenceAccumulator`), so
   TTS can start on sentence 1 while the LLM is still generating sentence 2.
4. Stream each sentence's audio (`clients.tts_client.OmniVoiceTtsClient`) into
   the segment as `SegmentChunkGenerated` events.

Barge-in: since we drive turn-taking ourselves (no server-side VAD telling us
the user interrupted), a loud mic frame arriving while a segment is open
cancels the in-flight turn and discards the avatar's buffer. As with Cartesia,
`SegmentGenerationCompleted` is published before `DiscardAvatarSpeechBuffer`
so the playback scheduler releases the write-active segment first.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import attrs
from openai.types.chat import ChatCompletionMessageParam

from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.conversation_engines import vad
from avaturn_live_streamer.conversation_engines.clients.llm_client import LlmClient
from avaturn_live_streamer.conversation_engines.clients.stt_client import SttClient
from avaturn_live_streamer.conversation_engines.clients.tts_client import OmniVoiceTtsClient
from avaturn_live_streamer.conversation_engines.configs import PipelineConversationEngineConfig
from avaturn_live_streamer.conversation_engines.sentence_splitter import SentenceAccumulator
from avaturn_live_streamer.core.logs import get_logger
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import (
    DiscardAvatarSpeechBuffer,
    InputTranscript,
    ResponseTranscript,
    ResponseTranscriptDelta,
    SegmentChunkGenerated,
    SegmentGenerationCompleted,
    SegmentGenerationStarted,
    ServiceLatencyMeasured,
    ServiceName,
    Shutdown,
    TextEchoEnqueueText,
    UserSpeechReceived,
)
from avaturn_live_streamer.management.types import SegmentId, make_segment_id
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer
from avaturn_live_streamer.utils.async_utils import cancel_and_wait_completion
from avaturn_live_streamer.utils.datetime import tzutcnow
from avaturn_live_streamer.utils.exceptions import async_log_entry_exit

_LOGGER = get_logger()

_DEFAULT_SYSTEM_PROMPT = (
    "You are a friendly, concise voice assistant. Speak naturally and keep "
    "answers under 50 words. Avoid emojis or unreadable symbols."
)


@attrs.define
class PipelineClient:
    _config: PipelineConversationEngineConfig
    stream_id: str
    _stt: SttClient = attrs.field(init=False)
    _llm: LlmClient = attrs.field(init=False)
    _tts: OmniVoiceTtsClient = attrs.field(init=False)
    _bus: EventBus = attrs.field(init=False)
    _accumulator: vad.TurnAccumulator = attrs.field(factory=vad.TurnAccumulator, init=False)
    _history: list[ChatCompletionMessageParam] = attrs.field(factory=list, init=False)
    _turn_task: asyncio.Task | None = attrs.field(default=None, init=False)
    _current_segment_id: SegmentId | None = attrs.field(default=None, init=False)

    @asynccontextmanager
    async def _segment(self) -> AsyncIterator[SegmentId]:
        segment_id = make_segment_id()
        self._current_segment_id = segment_id
        await self._bus.publish(SegmentGenerationStarted(segment_id=segment_id))
        try:
            yield segment_id
        finally:
            if self._current_segment_id == segment_id:
                self._current_segment_id = None
                await self._bus.publish(SegmentGenerationCompleted(segment_id=segment_id))

    async def _publish_latency(self, service: ServiceName, started_at: float) -> None:
        await self._bus.publish(
            ServiceLatencyMeasured(
                service=service,
                duration_ms=(time.monotonic() - started_at) * 1000,
                timestamp=tzutcnow().timestamp(),
            )
        )

    async def _speak(self, segment_id: SegmentId, text: str) -> None:
        tts = self._config.tts
        stream = self._tts.stream_speech_pcm(
            text,
            voice=tts.voice,
            instruct=tts.instruct,
            ref_audio=tts.ref_audio_path,
            ref_text=tts.ref_text,
            language=tts.language,
            speed=tts.speed,
        )
        started_at = time.monotonic()
        first_chunk = True
        async for chunk in stream:
            if first_chunk:
                await self._publish_latency("tts", started_at)
                first_chunk = False
            await self._bus.publish(SegmentChunkGenerated(segment_id=segment_id, buffer=chunk))

    def _messages(self) -> list[ChatCompletionMessageParam]:
        system_prompt = self._config.llm.system_prompt.strip() or _DEFAULT_SYSTEM_PROMPT
        return [{"role": "system", "content": system_prompt}, *self._history]

    async def _run_turn(self, user_audio: SpeechBuffer) -> None:
        stt_started_at = time.monotonic()
        transcript = await self._stt.transcribe(user_audio.to_bytes(), user_audio.sample_rate)
        await self._publish_latency("stt", stt_started_at)
        transcript = transcript.strip()
        if not transcript:
            return
        await self._bus.publish(
            InputTranscript(transcript=transcript, timestamp=tzutcnow().timestamp())
        )
        self._history.append({"role": "user", "content": transcript})

        reply = ""
        async with self._segment() as segment_id:
            sentences = SentenceAccumulator()
            llm_started_at = time.monotonic()
            first_token = True
            async for delta in self._llm.stream_reply(self._messages()):
                if first_token:
                    await self._publish_latency("llm", llm_started_at)
                    first_token = False
                reply += delta
                await self._bus.publish(
                    ResponseTranscriptDelta(delta=delta, timestamp=tzutcnow().timestamp())
                )
                for sentence in sentences.push(delta):
                    await self._speak(segment_id, sentence)
            trailing = sentences.flush()
            if trailing:
                await self._speak(segment_id, trailing)

        reply = reply.strip()
        if reply:
            self._history.append({"role": "assistant", "content": reply})
            await self._bus.publish(
                ResponseTranscript(transcript=reply, timestamp=tzutcnow().timestamp())
            )

    async def _run_standalone_speech(self, text: str) -> None:
        async with self._segment() as segment_id:
            await self._speak(segment_id, text)

    async def _cancel_turn(self, reason: str) -> None:
        if self._turn_task is not None and not self._turn_task.done():
            await cancel_and_wait_completion(self._turn_task, reason)
        self._turn_task = None

    async def _on_user_speech(self, buf: SpeechBuffer) -> None:
        if self._current_segment_id is not None and vad.is_speech(buf):
            # Barge-in: the turn task's `_segment()` finally-block closes the
            # open segment (publishing Completed) before we cancel finishes,
            # so Discard always follows Completed.
            await self._cancel_turn("barge-in")
            await self._bus.publish(DiscardAvatarSpeechBuffer())

        turn_audio = self._accumulator.push(buf)
        if turn_audio is not None:
            await self._cancel_turn("new turn started")
            self._turn_task = asyncio.create_task(self._run_turn(turn_audio))

    async def _handle_bus_events(self, bus: EventBus) -> None:
        self._bus = bus
        async with bus.subscribe(UserSpeechReceived, TextEchoEnqueueText, Shutdown) as sub:
            bus.ready()
            async for event in sub:
                match event:
                    case UserSpeechReceived(buffer=buf):
                        await self._on_user_speech(buf)
                    case TextEchoEnqueueText(text=text):
                        await self._cancel_turn("text-echo enqueued")
                        self._turn_task = asyncio.create_task(self._run_standalone_speech(text))
                    case Shutdown():
                        await self._cancel_turn("shutdown")
                        return

    @async_log_entry_exit
    async def run(self, bus: EventBus, clocks: StreamClocks) -> None:
        cfg = self._config
        self._stt = SttClient(
            base_url=cfg.stt.base_url,
            model=cfg.stt.model,
            api_key=cfg.stt.api_key,
            language=cfg.stt.language,
        )
        self._llm = LlmClient(
            base_url=cfg.llm.base_url, model=cfg.llm.model, api_key=cfg.llm.api_key
        )
        self._tts = OmniVoiceTtsClient(base_url=cfg.tts.base_url, api_key=cfg.tts.api_key)
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(
                    self._handle_bus_events(bus.clone()), name="PipelineClient._handle_bus_events"
                )
                bus.ready()
        finally:
            await self._stt.aclose()
            await self._llm.aclose()
            await self._tts.aclose()
