# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Progressive MP3 -> PCM decode.

Shared by any client that receives a streamed MP3 byte sequence and needs
mono int16 `SpeechBuffer` chunks out of it as they arrive, rather than
buffering the whole thing first: `clients.tts_client.OmniVoiceTtsClient`
(OmniVoiceTTS's `/tts/stream-chunks`) and `external_agent_client`'s optional
`"mp3"` audio format both use this.
"""

import asyncio
import os
import threading
from collections.abc import AsyncIterator
from contextlib import suppress

import av

from avaturn_live_streamer import constant
from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer
from avaturn_live_streamer.utils.async_utils import run_in_thread


async def decode_mp3_stream(
    byte_iter: AsyncIterator[bytes], sample_rate: int = constant.NATIVE_SPEECH_SAMPLE_RATE
) -> AsyncIterator[SpeechBuffer]:
    """Bridge an async byte stream of MP3-encoded audio into PyAV's blocking
    decode API, yielding mono int16 PCM chunks at `sample_rate` as they decode.

    PyAV's decoder is synchronous, so it runs in a background thread reading
    from one end of an OS pipe; a second task copies bytes from the async
    byte stream into the other end. Decoded frames are handed back to this
    coroutine via an `asyncio.Queue`.
    """
    loop = asyncio.get_running_loop()
    read_fd, write_fd = os.pipe()
    out_queue: asyncio.Queue[SpeechBuffer | Exception | None] = asyncio.Queue()

    def _decode_worker() -> None:
        try:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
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
        buffer = SpeechBuffer(arr, sample_rate)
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
