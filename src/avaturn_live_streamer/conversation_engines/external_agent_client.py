# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

""""External agent" conversation engine.

For callers that already have their own STT/LLM/TTS and just need the avatar
rendered from audio they already produced: this engine does none of that
itself. It waits for an authenticated external process to attach over a
WebSocket (see `local_stream_cli.py`'s `/agent/audio` route, which does the
auth check and hands the connection to `attach_websocket`) and drives the
avatar directly from the audio it sends.

Wire protocol: JSON text frames for control, binary frames for audio.
    -> {"type": "session_start", "sample_rate": 24000, "format": "pcm16"}
       (optional; sample_rate defaults to NATIVE_SPEECH_SAMPLE_RATE, format to
       "pcm16". `sample_rate` only applies to "pcm16" -- MP3 is self-describing.)
    -> {"type": "turn_start"}
    -> <binary frames: PCM16 mono at the negotiated sample_rate, or a
        continuous MP3 byte stream if format is "mp3">
    -> {"type": "turn_end"}
    -> {"type": "interrupt"}   (barge-in: stop current playback immediately)

Turn boundaries are explicit rather than inferred (contrast with
`PipelineClient`'s silence-based `vad.TurnAccumulator`) since here the sender
fully controls its own output and can tell us precisely, which is strictly
more accurate. As with Cartesia/Pipeline, `SegmentGenerationCompleted` is
always published before `DiscardAvatarSpeechBuffer` so the playback scheduler
releases the write-active segment first.

Audio arriving outside an open turn is dropped (and logged). A second
connection replaces (closes) an already-attached one. `TextEchoEnqueueText`
isn't supported -- this engine has no TTS of its own to inject text into.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any, Literal

import attrs
from fastapi import WebSocket, WebSocketDisconnect

from avaturn_live_streamer import constant
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.conversation_engines.audio_codec import decode_mp3_stream
from avaturn_live_streamer.conversation_engines.configs import (
    ExternalAgentConversationEngineConfig,
)
from avaturn_live_streamer.core.logs import get_logger
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import (
    DiscardAvatarSpeechBuffer,
    SegmentChunkGenerated,
    SegmentGenerationCompleted,
    SegmentGenerationStarted,
    Shutdown,
    TextEchoEnqueueText,
)
from avaturn_live_streamer.management.types import SegmentId, make_segment_id
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer
from avaturn_live_streamer.utils.exceptions import async_log_entry_exit

_LOGGER = get_logger()

AudioFormat = Literal["pcm16", "mp3"]


class _Mp3TurnDecoder:
    """Feeds a per-turn MP3 byte stream through `decode_mp3_stream`, publishing
    each decoded PCM chunk for `segment_id` as it becomes available.

    Push-based (`feed`/`finish`) because bytes arrive one WebSocket frame at a
    time from `attach_websocket`'s receive loop, not as a ready-made async
    iterator; the queue below is the bridge between the two.
    """

    def __init__(self, bus: EventBus, segment_id: SegmentId) -> None:
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._task = asyncio.create_task(self._run(bus, segment_id))

    async def _iter_input(self) -> AsyncIterator[bytes]:
        while (chunk := await self._queue.get()) is not None:
            yield chunk

    async def _run(self, bus: EventBus, segment_id: SegmentId) -> None:
        try:
            async for pcm_chunk in decode_mp3_stream(self._iter_input()):
                await bus.publish(SegmentChunkGenerated(segment_id=segment_id, buffer=pcm_chunk))
        except Exception:
            # A malformed MP3 turn shouldn't take down the whole connection --
            # log and let the turn end up with whatever audio decoded so far.
            _LOGGER.exception(
                "external_agent: mp3 decode failed for segment", segment_id=segment_id
            )

    def feed(self, raw_bytes: bytes) -> None:
        self._queue.put_nowait(raw_bytes)

    async def finish(self) -> None:
        """Signal end of input and wait for all buffered audio to be published."""
        self._queue.put_nowait(None)
        await self._task


@attrs.define
class _ConnectionState:
    sample_rate: int = constant.NATIVE_SPEECH_SAMPLE_RATE
    audio_format: AudioFormat = "pcm16"
    segment_id: SegmentId | None = None
    mp3_decoder: _Mp3TurnDecoder | None = None


@attrs.define
class ExternalAgentClient:
    _config: ExternalAgentConversationEngineConfig
    stream_id: str
    _bus: EventBus = attrs.field(init=False)
    _bus_ready: asyncio.Event = attrs.field(factory=asyncio.Event, init=False)
    _websocket: WebSocket | None = attrs.field(default=None, init=False)

    async def attach_websocket(self, websocket: WebSocket) -> None:
        """Take over driving the avatar from this WebSocket connection.

        Runs until the agent disconnects; the engine keeps running afterwards
        (waiting for a reconnect) until the session itself ends via
        `Shutdown`. Safe to call again after a disconnect.
        """
        await self._bus_ready.wait()
        if self._websocket is not None:
            with contextlib.suppress(Exception):
                await self._websocket.close()
        self._websocket = websocket

        state = _ConnectionState()
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if (text := message.get("text")) is not None:
                    await self._handle_control_message(json.loads(text), state)
                elif (raw_bytes := message.get("bytes")) is not None:
                    await self._handle_audio_bytes(raw_bytes, state)
        except WebSocketDisconnect:
            pass
        finally:
            await self._close_current_turn(state)
            if self._websocket is websocket:
                self._websocket = None

    async def _close_current_turn(self, state: _ConnectionState) -> None:
        if state.segment_id is None:
            return
        if state.mp3_decoder is not None:
            await state.mp3_decoder.finish()
            state.mp3_decoder = None
        await self._bus.publish(SegmentGenerationCompleted(segment_id=state.segment_id))
        state.segment_id = None

    async def _handle_control_message(self, event: dict[str, Any], state: _ConnectionState) -> None:
        match event.get("type"):
            case "session_start":
                state.sample_rate = int(event.get("sample_rate") or state.sample_rate)
                audio_format = event.get("format", "pcm16")
                if audio_format not in ("pcm16", "mp3"):
                    _LOGGER.warning(
                        "external_agent: unknown audio format, defaulting to pcm16",
                        format=audio_format,
                    )
                    audio_format = "pcm16"
                state.audio_format = audio_format
            case "turn_start":
                await self._close_current_turn(state)
                state.segment_id = make_segment_id()
                await self._bus.publish(SegmentGenerationStarted(segment_id=state.segment_id))
                if state.audio_format == "mp3":
                    state.mp3_decoder = _Mp3TurnDecoder(self._bus, state.segment_id)
            case "turn_end":
                await self._close_current_turn(state)
            case "interrupt":
                await self._close_current_turn(state)
                await self._bus.publish(DiscardAvatarSpeechBuffer())
            case _:
                _LOGGER.warning("external_agent: unknown control message", event=event)

    async def _handle_audio_bytes(self, raw_bytes: bytes, state: _ConnectionState) -> None:
        if state.segment_id is None:
            _LOGGER.warning("external_agent: audio received outside a turn, dropping")
            return
        if state.audio_format == "mp3":
            assert state.mp3_decoder is not None
            state.mp3_decoder.feed(raw_bytes)
            return
        buffer = SpeechBuffer.from_bytes(raw_bytes, state.sample_rate).resample(
            constant.NATIVE_SPEECH_SAMPLE_RATE
        )
        await self._bus.publish(SegmentChunkGenerated(segment_id=state.segment_id, buffer=buffer))

    async def _handle_bus_events(self, bus: EventBus) -> None:
        async with bus.subscribe(TextEchoEnqueueText, Shutdown) as sub:
            bus.ready()
            async for event in sub:
                match event:
                    case TextEchoEnqueueText():
                        _LOGGER.warning("TextEchoEnqueueText not supported by external_agent CE")
                    case Shutdown():
                        if self._websocket is not None:
                            with contextlib.suppress(Exception):
                                await self._websocket.close()
                        return

    @async_log_entry_exit
    async def run(self, bus: EventBus, clocks: StreamClocks) -> None:
        self._bus = bus
        self._bus_ready.set()
        handler_bus = bus.clone()
        bus.ready()
        await self._handle_bus_events(handler_bus)
