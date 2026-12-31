"""The character's voice. Replace EspeakVoice with the chosen TTS model later.

A voice has `sample_rate` and `speak(text, lang)`: an async generator of mono PCM16
bytes. It is closed when the user interrupts and must then stop working at once.
"""
import asyncio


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
