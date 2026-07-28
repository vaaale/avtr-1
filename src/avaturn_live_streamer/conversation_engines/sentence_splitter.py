# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Incremental sentence-boundary splitter.

Lets the pipeline engine start TTS on the first sentence of an LLM reply
while later sentences are still streaming in, instead of waiting for the
whole reply before speaking.
"""

import re


class SentenceAccumulator:
    _BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, min_chars: int = 8) -> None:
        self._buffer = ""
        self._min_chars = min_chars

    def push(self, delta: str) -> list[str]:
        """Feed a text delta. Returns any newly completed sentences."""
        self._buffer += delta
        parts = self._BOUNDARY_RE.split(self._buffer)
        if len(parts) <= 1:
            return []
        *complete, self._buffer = parts

        out: list[str] = []
        for part in complete:
            part = part.strip()
            if not part:
                continue
            if out and len(part) < self._min_chars:
                out[-1] = f"{out[-1]} {part}"
            else:
                out.append(part)
        return out

    def flush(self) -> str | None:
        """Return and clear whatever text remains (the reply's final, unterminated sentence)."""
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None
