"""The character's voice: a TTS model from the evaluation, or a robotic placeholder.

A voice has `sample_rate` and `speak(text, lang)`: an async generator of mono PCM16
bytes. It is closed when the user interrupts and must then stop working at once.
"""
import asyncio
import itertools
import json
import subprocess
import threading
from pathlib import Path

from bench.io import load_config

ROOT = Path(__file__).parent.parent


class EspeakVoice:
    """Robotic placeholder from espeak-ng, run as a separate program (GPL-3.0)."""

    sample_rate = 22050

    def __init__(self):
        self.tagger = None

    def kana(self, text):
        """espeak-ng cannot read kanji, so give it each word's reading instead."""
        import fugashi

        self.tagger = self.tagger or fugashi.Tagger()
        return "".join(getattr(w.feature, "pron", None) or w.surface for w in self.tagger(text))

    names = {"vi": "vi", "en": "en-us", "ja": "ja"}

    async def speak(self, text, lang):
        if lang == "ja":
            text = self.kana(text)
        p = await asyncio.create_subprocess_exec(
            "espeak-ng", "-v", self.names[lang], "-s", "160", "--stdin", "--stdout",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            p.stdin.write(text.encode())
            p.stdin.close()
            await p.stdout.readexactly(44)  # WAV header
            while True:
                try:
                    chunk = await p.stdout.readexactly(4096)
                except asyncio.IncompleteReadError as e:
                    chunk = e.partial[:len(e.partial) // 2 * 2]
                if not chunk:
                    break
                yield chunk
        finally:
            if p.returncode is None:
                try:
                    p.kill()
                except ProcessLookupError:
                    pass
            await p.wait()


class VoiceError(RuntimeError):
    """A failure with a message fit to show on the page."""


class ModelVoice:
    """A streaming TTS model, run by live/voice_worker.py in the model's own environment.

    `ref` is a recording of the voice to copy. It serves all three languages, unless one
    has its own recording beside it: mai.vi.wav gives Vietnamese a native accent. The model makes one sentence at a time.
    """

    def __init__(self, model, ref, device="cuda", command=None):
        if command is None:
            env = ROOT / ".work/envs" / load_config("candidates")[model]["env"] / "bin/python"
            if not env.exists():
                raise VoiceError(f"{model} is not installed. See the README.")
            if not Path(ref).exists():
                raise VoiceError(f"No voice recording at {ref}. See the README.")
            command = [str(env), "-m", "live.voice_worker", model, "--ref", str(Path(ref).resolve()), "--device", device]
        self.process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.ids, self.waiting, self.lock = itertools.count(1), {}, threading.Lock()
        kind, _, data = self._frame()
        if kind != b"R":
            raise VoiceError(f"{model} did not start. The reason is printed above.")
        self.sample_rate = json.loads(data)["sample_rate"]
        threading.Thread(target=self._listen, daemon=True).start()

    def _frame(self):
        head = self.process.stdout.read(9)
        if len(head) < 9:
            return b"", 0, b""  # the worker has gone
        size = int.from_bytes(head[5:], "little")
        return head[:1], int.from_bytes(head[1:5], "little"), self.process.stdout.read(size)

    def _listen(self):
        while True:
            kind, n, data = self._frame()
            with self.lock:
                targets = [self.waiting.get(n)] if kind else list(self.waiting.values())
                self.waiting = self.waiting if kind else None
            for put in filter(None, targets):
                put((kind, data))
            if not kind:
                return

    def _tell(self, msg):
        self.process.stdin.write(json.dumps(msg).encode() + b"\n")
        self.process.stdin.flush()

    async def speak(self, text, lang):
        loop, inbox, n, ended = asyncio.get_running_loop(), asyncio.Queue(), next(self.ids), False

        def put(item):
            try:
                loop.call_soon_threadsafe(inbox.put_nowait, item)
            except RuntimeError:
                pass  # the server is shutting down

        with self.lock:
            if self.waiting is None:
                raise VoiceError("The voice stopped. Restart the server.")
            self.waiting[n] = put
        try:
            self._tell({"id": n, "text": text, "lang": lang})
            while True:
                kind, data = await inbox.get()
                if kind == b"A":
                    yield data
                    continue
                ended = True
                if kind == b"E":
                    return
                raise VoiceError(f"The voice failed: {data.decode()}" if kind else "The voice stopped. Restart the server.")
        except BrokenPipeError:
            ended = True
            raise VoiceError("The voice stopped. Restart the server.") from None
        finally:
            with self.lock:
                if self.waiting:
                    self.waiting.pop(n, None)
            if not ended:
                try:
                    self._tell({"cancel": n})
                except OSError:
                    pass

    def close(self):
        self.process.terminate()
        self.process.wait()
