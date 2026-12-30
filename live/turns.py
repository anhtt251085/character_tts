"""Decide when the user starts, stops and interrupts. No I/O, so it is easy to test.

Input is one speech probability per 32 ms microphone frame.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 512  # samples, what Silero VAD expects
FRAME_MS = 1000 * FRAME / SR


@dataclass
class TurnConfig:
    start_prob: float = 0.5
    stop_prob: float = 0.35     # lower than start_prob, so speech does not flicker
    start_ms: int = 96          # speech needed to open a turn
    barge_in_ms: int = 256      # more while the character talks: coughs and echo are short
    end_silence_ms: int = 600   # a shorter wait replies faster but cuts people off mid-thought
    pre_roll_ms: int = 320      # audio kept from before detection, so first syllables survive
    max_turn_ms: int = 30000


class TurnTaker:
    def __init__(self, config=None):
        self.c = config or TurnConfig()
        self.pre = deque(maxlen=self._frames(self.c.pre_roll_ms) + self._frames(self.c.barge_in_ms))
        self.audio, self.run, self.silence = None, 0, 0

    @staticmethod
    def _frames(ms):
        return max(1, round(ms / FRAME_MS))

    def feed(self, frame, prob, character_talking):
        """Returns None, ("start", None) or ("end", audio)."""
        c = self.c
        if self.audio is None:
            self.pre.append(frame)
            self.run = self.run + 1 if prob >= c.start_prob else 0
            need = self._frames(c.barge_in_ms if character_talking else c.start_ms)
            if self.run < need:
                return None
            keep = need + self._frames(c.pre_roll_ms)
            self.audio, self.silence = list(self.pre)[-keep:], 0
            return "start", None
        self.audio.append(frame)
        self.silence = self.silence + 1 if prob < c.stop_prob else 0
        if self.silence < self._frames(c.end_silence_ms) and len(self.audio) < self._frames(c.max_turn_ms):
            return None
        audio = np.concatenate(self.audio)
        self.audio, self.run = None, 0
        self.pre.clear()
        return "end", audio
