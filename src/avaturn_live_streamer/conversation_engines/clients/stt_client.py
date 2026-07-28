# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""OpenAI-compatible speech-to-text REST client.

Targets any server implementing ``POST /v1/audio/transcriptions`` the way
OpenAI does (verified here against Speaches: https://github.com/speaches-ai/speaches).
Deliberately has no dependency on ``EventBus``/``SpeechBuffer`` beyond a raw
PCM payload, so it can be reused outside the live-avatar bus pipeline (e.g. a
future standalone transcription API).
"""

import io
import wave

import attrs
import httpx


@attrs.define
class SttClient:
    base_url: str
    model: str = ""
    api_key: str | None = None
    language: str | None = None
    _http: httpx.AsyncClient = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        self._http = httpx.AsyncClient(base_url=self.base_url.rstrip("/"), timeout=60.0)

    async def aclose(self) -> None:
        await self._http.aclose()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    async def list_models(self) -> list[str]:
        r = await self._http.get("/v1/models", headers=self._headers())
        r.raise_for_status()
        return [str(m["id"]) for m in r.json().get("data", []) if m.get("id")]

    async def transcribe(self, pcm16_mono: bytes, sample_rate: int) -> str:
        """Transcribe a mono 16-bit PCM buffer. Returns the transcript text."""
        wav_bytes = _wrap_wav(pcm16_mono, sample_rate)
        data: dict[str, str] = {"model": self.model}
        if self.language:
            data["language"] = self.language
        r = await self._http.post(
            "/v1/audio/transcriptions",
            data=data,
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            headers=self._headers(),
        )
        r.raise_for_status()
        payload = r.json()
        return str(payload.get("text", "")).strip()


def _wrap_wav(pcm16_mono: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm16_mono)
    return buf.getvalue()
