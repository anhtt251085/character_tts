"""One conversation: microphone frames in, events and voice audio out.

Every reply has a turn number. An interruption cancels the turn on the server and
tells the client to drop its buffered audio; anything still arriving with an old
turn number is ignored on both sides, so no stale speech is played.
"""
import asyncio
import contextlib
import time

import numpy as np

from .brain import BrainError, sentences
from .spoken import spoken
from .turns import FRAME, SR, TurnTaker
from .voice import VoiceError


class Session:
    def __init__(self, *, vad, transcribe, brain, voice, send, send_audio, log=lambda row: None, lang="vi",
                 turns=None, clock=time.monotonic):
        self.vad, self.transcribe, self.brain, self.voice = vad, transcribe, brain, voice
        self.send, self.send_audio, self.log, self.lang, self.clock = send, send_audio, log, lang, clock
        self.turns = turns or TurnTaker()
        self.history, self.pending = [], np.zeros(0, dtype=np.float32)
        self.turn, self.task, self.heard_audio = 0, None, None
        self.talking = False       # the client is playing, or about to play, this turn
        self.reply = None          # history entry, sentence start times and audio length of this turn
        self.times = {}

    async def feed(self, pcm):
        """Accept PCM16 bytes of any length."""
        x = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.pending = np.concatenate([self.pending, x])
        while len(self.pending) >= FRAME:
            frame, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            event = self.turns.feed(frame, self.vad(frame), self.talking)
            if event and event[0] == "start":
                await self._user_started()
            elif event:
                await self._user_stopped(event[1])

    async def _user_started(self):
        busy = self.task is not None and not self.task.done()
        if self.talking:
            await self._cancel("interrupted")
        elif busy:
            # They paused, then went on before any reply was heard: one longer turn.
            await self._cancel("continued")
        else:
            self.heard_audio = None
        await self.send({"type": "listening"})

    async def _user_stopped(self, audio):
        if self.heard_audio is not None:
            audio = np.concatenate([self.heard_audio, audio])
        self.heard_audio = audio
        self.turn += 1
        silence = self.turns.c.end_silence_ms / 1000
        self.times = {"turn": self.turn, "lang": self.lang, "user_s": round(len(audio) / SR, 2),
                      "_end": self.clock() - silence}
        await self.send({"type": "thinking", "turn": self.turn})
        self.task = asyncio.create_task(self._respond(self.turn, audio, self.lang))

    async def _cancel(self, outcome):
        if self.task and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        if outcome == "interrupted":
            self.heard_audio = None
        elif "heard" in self.times:
            # Nothing was played: drop this turn, the merged one will add the full text.
            while self.history and self.history.pop()["role"] != "user":
                pass
        self._finish(outcome)
        await self.send({"type": "stop", "turn": self.turn, "reason": outcome})

    def _mark(self, name):
        self.times.setdefault(name, round(1000 * (self.clock() - self.times["_end"])))

    def _finish(self, outcome):
        self.talking = False
        if self.times:
            self.log({k: v for k, v in self.times.items() if k != "_end"} | {"outcome": outcome})
            self.times = {}

    async def _respond(self, turn, audio, lang):
        try:
            text = await self.transcribe(audio, lang)
            self._mark("heard")
            if not any(c.isalnum() for c in text):
                self._finish("no_words")
                await self.send({"type": "idle", "turn": turn})
                return
            self.history.append({"role": "user", "text": text})
            await self.send({"type": "user_text", "turn": turn, "text": text})
            await self._speak(turn, lang)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            self._finish("error")
            message = str(e) if isinstance(e, (BrainError, VoiceError)) else f"{type(e).__name__}: {e}"
            await self.send({"type": "error", "turn": turn, "message": message})

    async def _speak(self, turn, lang):
        """Read text and make audio side by side, so a slow voice never holds up the brain."""
        queue = asyncio.Queue()

        async def think():
            try:
                async with contextlib.aclosing(self.brain.reply(list(self.history), lang)) as pieces:
                    async with contextlib.aclosing(sentences(pieces)) as lines:
                        async for line in lines:
                            self._mark("first_text")
                            queue.put_nowait(line)
                queue.put_nowait(None)
            except Exception as e:
                queue.put_nowait(e)

        thinking = asyncio.create_task(think())
        entry = {"role": "assistant", "text": ""}
        reply = self.reply = {"turn": turn, "entry": entry, "lines": [], "seconds": 0.0}
        try:
            while (line := await queue.get()) is not None:
                if isinstance(line, Exception):
                    raise line
                if not entry["text"]:
                    self.history.append(entry)
                reply["lines"].append((reply["seconds"], line))
                entry["text"] = " ".join(t for _, t in reply["lines"])
                await self.send({"type": "character_text", "turn": turn, "text": line})
                async with contextlib.aclosing(self.voice.speak(spoken(line, lang), lang)) as chunks:
                    async for chunk in chunks:
                        self._mark("first_audio")
                        self.talking = True
                        reply["seconds"] += len(chunk) / 2 / self.voice.sample_rate
                        await self.send_audio(turn, chunk)
            if not reply["lines"]:
                self._finish("empty_reply")
            await self.send({"type": "audio_end", "turn": turn})
        finally:
            thinking.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await thinking

    async def client(self, msg):
        """Playback reports and settings from the client."""
        kind = msg.get("type")
        if kind == "lang" and msg.get("lang") in ("vi", "en", "ja"):
            self.lang = msg["lang"]
        elif kind == "stopped" and self.reply and msg.get("turn") == self.reply["turn"]:
            # Forget sentences the user never heard, or the character will refer to them.
            played = float(msg.get("played_s", 0))
            heard = [t for start, t in self.reply["lines"] if start < played]
            entry = self.reply["entry"]
            if heard:
                entry["text"] = " ".join(heard) + " …"
            else:
                self.history[:] = [h for h in self.history if h is not entry]
            await self.send({"type": "heard", "turn": msg["turn"], "lines": len(heard)})
        elif msg.get("turn") != self.turn or not self.times:
            return
        elif kind == "started":
            self._mark("playing")
            await self.send({"type": "delay", "turn": self.turn, "ms": self.times["playing"]})
        elif kind == "finished":
            self._finish("completed")

    async def close(self):
        if self.task and not self.task.done():
            self.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.task
        self._finish("disconnected")
