# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Energy-based end-of-turn detection.

The pipeline engine's STT/TTS backends have no native turn boundary (unlike
OpenAI Realtime's server-side VAD or Cartesia's agent), so we detect turns
client-side: accumulate mic frames while the user is talking, and declare the
turn complete after a silence hangover.
"""

import math
from fractions import Fraction

import attrs
import numpy as np

from avaturn_live_streamer.speech.speech_buffer import SpeechBuffer

DEFAULT_SILENCE_THRESHOLD_DBFS = -45.0
DEFAULT_SILENCE_HANGOVER = Fraction(700, 1000)
DEFAULT_MIN_SPEECH_DURATION = Fraction(250, 1000)


def rms_dbfs(buffer: SpeechBuffer) -> float:
    if buffer.is_empty:
        return -120.0
    arr = np.frombuffer(buffer.to_bytes(), dtype="<i2").astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(arr * arr))) + 1e-9
    return 20.0 * math.log10(rms)


def is_speech(buffer: SpeechBuffer, threshold_dbfs: float = DEFAULT_SILENCE_THRESHOLD_DBFS) -> bool:
    return rms_dbfs(buffer) >= threshold_dbfs


@attrs.define
class TurnAccumulator:
    silence_threshold_dbfs: float = DEFAULT_SILENCE_THRESHOLD_DBFS
    silence_hangover: Fraction = DEFAULT_SILENCE_HANGOVER
    min_speech_duration: Fraction = DEFAULT_MIN_SPEECH_DURATION

    _chunks: list[SpeechBuffer] = attrs.field(factory=list, init=False)
    _speech_duration: Fraction = attrs.field(default=Fraction(0), init=False)
    _silence_duration: Fraction = attrs.field(default=Fraction(0), init=False)
    _has_speech: bool = attrs.field(default=False, init=False)

    def push(self, buffer: SpeechBuffer) -> SpeechBuffer | None:
        """Feed one mic frame. Returns the finished utterance once a
        silence hangover follows speech, else None."""
        self._chunks.append(buffer)
        if is_speech(buffer, self.silence_threshold_dbfs):
            self._has_speech = True
            self._speech_duration += buffer.duration
            self._silence_duration = Fraction(0)
            return None

        self._silence_duration += buffer.duration
        if self._has_speech and self._silence_duration >= self.silence_hangover:
            if self._speech_duration >= self.min_speech_duration:
                return self._finalize()
            self._reset()
        return None

    def has_pending_speech(self) -> bool:
        return self._has_speech

    def _finalize(self) -> SpeechBuffer:
        result = SpeechBuffer.concat(self._chunks)
        self._reset()
        return result

    def _reset(self) -> None:
        self._chunks = []
        self._speech_duration = Fraction(0)
        self._silence_duration = Fraction(0)
        self._has_speech = False
