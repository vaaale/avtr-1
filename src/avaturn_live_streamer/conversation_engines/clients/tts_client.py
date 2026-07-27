# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""OmniVoiceTTS custom API client. https://github.com/Hangry-Labs/OmniVoiceTTS

Uses the progressive-streaming endpoint (`/tts/stream-chunks`) rather than the
OpenAI-compatible `/v1/audio/speech` so long replies start playing before
generation finishes server-side. The response is a chunked-transfer MP3
stream (24kHz mono, matching `constant.NATIVE_SPEECH_SAMPLE_RATE`); we decode
it progressively with PyAV as bytes arrive rather than buffering the whole
reply first, since sentence-level TTS calls can still run several seconds.

No dependency on `EventBus`/`SpeechBuffer` beyond the audio payload, so this
is reusable outside the live-avatar bus pipeline (e.g. a future standalone
voice-design/cloning API).
"""

import asyncio
import os
import threading
from collections.abc import AsyncIterator
from contextlib import suppress

import attrs
import av
import httpx
from pydantic import BaseModel

from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer
from avaturn_live_streamer.utils.async_utils import run_in_thread

_STREAM_SAMPLE_RATE = 24_000


class VoiceInfo(BaseModel):
    id: str
    name: str
    language: str | None = None
    language_name: str | None = None
    profile_type: str | None = None


class VoiceDesignCategory(BaseModel):
    id: str
    label: str
    options: list[str]
    note: str | None = None


class VoiceDesignOptions(BaseModel):
    categories: list[VoiceDesignCategory]
    separator: str = ", "


@attrs.define
class OmniVoiceTtsClient:
    base_url: str
    api_key: str | None = None
    _http: httpx.AsyncClient = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        self._http = httpx.AsyncClient(base_url=self.base_url.rstrip("/"), timeout=60.0)

    async def aclose(self) -> None:
        await self._http.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def list_voices(self) -> list[VoiceInfo]:
        r = await self._http.get("/tts/voices", headers=self._headers())
        r.raise_for_status()
        return [VoiceInfo.model_validate(v) for v in r.json().get("voices", [])]

    async def voice_design_options(self) -> VoiceDesignOptions:
        r = await self._http.get("/tts/voice-design/options", headers=self._headers())
        r.raise_for_status()
        return VoiceDesignOptions.model_validate(r.json())

    async def upload_reference_audio(self, filename: str, data: bytes, content_type: str) -> str:
        """Upload a reference audio sample, returning the server-side path.

        `ref_audio` on `/tts/generate` and `/tts/stream-chunks` is a server
        filesystem path (checked against a safe-root allowlist), not inline
        bytes, so a clone request is always this two-step upload-then-refer
        flow.
        """
        r = await self._http.post(
            "/gradio_api/upload",
            files={"files": (filename, data, content_type)},
            headers=self._headers(),
        )
        r.raise_for_status()
        paths = r.json()
        if not paths:
            raise RuntimeError("OmniVoiceTTS upload returned no path")
        return str(paths[0])

    async def stream_speech_pcm(
        self,
        text: str,
        *,
        voice: str | None = None,
        instruct: str | None = None,
        ref_audio: str | None = None,
        ref_text: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> AsyncIterator[SpeechBuffer]:
        """Synthesize `text`, yielding 24kHz mono PCM chunks as they decode."""
        payload: dict[str, object] = {"text": text, "output_format": "mp3", "speed": speed}
        if voice:
            payload["voice"] = voice
        if instruct:
            payload["instruct"] = instruct
        if ref_audio:
            payload["ref_audio"] = ref_audio
        if ref_text:
            payload["ref_text"] = ref_text
        if language:
            payload["language"] = language

        async with self._http.stream(
            "POST", "/tts/stream-chunks", json=payload, headers=self._headers()
        ) as response:
            response.raise_for_status()
            async for chunk in _decode_mp3_stream(response.aiter_bytes()):
                yield chunk


async def _decode_mp3_stream(byte_iter: AsyncIterator[bytes]) -> AsyncIterator[SpeechBuffer]:
    """Bridge an async byte stream into PyAV's blocking decode API.

    PyAV's decoder is synchronous, so it runs in a background thread reading
    from one end of an OS pipe; a second task copies bytes from the async
    HTTP stream into the other end. Decoded frames are handed back to this
    coroutine via an `asyncio.Queue`.
    """
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    out_queue: asyncio.Queue[SpeechBuffer | Exception | None] = asyncio.Queue()

    def _decode_worker() -> None:
        try:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=_STREAM_SAMPLE_RATE)
            with os.fdopen(read_fd, "rb") as f, av.open(f, mode="r", format="mp3") as container:
                stream = container.streams.audio[0]
                for frame in container.decode(stream):
                    for out_frame in resampler.resample(frame):
                        _emit(out_frame)
                for out_frame in resampler.resample(None):
                    _emit(out_frame)
        except Exception as exc:  # decoder errors surface to the async consumer
            loop.call_soon_threadsafe(out_queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(out_queue.put_nowait, None)

    def _emit(frame: "av.AudioFrame") -> None:
        arr = frame.to_ndarray().reshape(-1).astype("<i2")
        buffer = SpeechBuffer(arr, _STREAM_SAMPLE_RATE)
        loop.call_soon_threadsafe(out_queue.put_nowait, buffer)

    def _write_all(fd: int, data: bytes) -> None:
        while data:
            n = os.write(fd, data)
            data = data[n:]

    async def _feed() -> None:
        try:
            async for chunk in byte_iter:
                if chunk:
                    await run_in_thread(_write_all, write_fd, chunk)
        finally:
            os.close(write_fd)

    decoder_thread = threading.Thread(target=_decode_worker, daemon=True)
    decoder_thread.start()
    feed_task = asyncio.create_task(_feed())
    try:
        while True:
            item = await out_queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        if not feed_task.done():
            feed_task.cancel()
        with suppress(asyncio.CancelledError):
            await feed_task
