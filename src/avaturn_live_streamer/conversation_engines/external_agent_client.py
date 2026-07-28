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
    -> {"type": "session_start", "sample_rate": 24000}   (optional; defaults to NATIVE_SPEECH_SAMPLE_RATE)
    -> {"type": "turn_start"}
    -> <binary PCM16 mono frames at the negotiated sample_rate>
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
from typing import Any

import attrs
from fastapi import WebSocket, WebSocketDisconnect

from avaturn_live_streamer import constant
from avaturn_live_streamer.clocks import StreamClocks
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

        sample_rate = constant.NATIVE_SPEECH_SAMPLE_RATE
        segment_id: SegmentId | None = None
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if (text := message.get("text")) is not None:
                    segment_id, sample_rate = await self._handle_control_message(
                        json.loads(text), segment_id, sample_rate
                    )
                elif (raw_bytes := message.get("bytes")) is not None:
                    segment_id = await self._handle_audio_bytes(raw_bytes, segment_id, sample_rate)
        except WebSocketDisconnect:
            pass
        finally:
            if segment_id is not None:
                await self._bus.publish(SegmentGenerationCompleted(segment_id=segment_id))
            if self._websocket is websocket:
                self._websocket = None

    async def _handle_control_message(
        self, event: dict[str, Any], segment_id: SegmentId | None, sample_rate: int
    ) -> tuple[SegmentId | None, int]:
        match event.get("type"):
            case "session_start":
                sample_rate = int(event.get("sample_rate") or sample_rate)
            case "turn_start":
                if segment_id is not None:
                    await self._bus.publish(SegmentGenerationCompleted(segment_id=segment_id))
                segment_id = make_segment_id()
                await self._bus.publish(SegmentGenerationStarted(segment_id=segment_id))
            case "turn_end":
                if segment_id is not None:
                    await self._bus.publish(SegmentGenerationCompleted(segment_id=segment_id))
                    segment_id = None
            case "interrupt":
                if segment_id is not None:
                    await self._bus.publish(SegmentGenerationCompleted(segment_id=segment_id))
                    segment_id = None
                await self._bus.publish(DiscardAvatarSpeechBuffer())
            case _:
                _LOGGER.warning("external_agent: unknown control message", event=event)
        return segment_id, sample_rate

    async def _handle_audio_bytes(
        self, raw_bytes: bytes, segment_id: SegmentId | None, sample_rate: int
    ) -> SegmentId | None:
        if segment_id is None:
            _LOGGER.warning("external_agent: audio received outside a turn, dropping")
            return segment_id
        buffer = SpeechBuffer.from_bytes(raw_bytes, sample_rate).resample(
            constant.NATIVE_SPEECH_SAMPLE_RATE
        )
        await self._bus.publish(SegmentChunkGenerated(segment_id=segment_id, buffer=buffer))
        return segment_id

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
