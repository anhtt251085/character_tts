"""Let a voice read lines in the character's style, exactly as the live loop would.

    .work/envs/live/bin/python -m live.voice_samples --voice VCP2 --out private/voice/samples
"""
import argparse
import asyncio
import time
from pathlib import Path

import numpy as np

from .spoken import spoken
from .voice import ModelVoice

LINES = {
    "vi": {"greeting": "Dạ, chào bạn. Mình là Mai, rất vui được trò chuyện cùng bạn.",
           "sad": "Ôi, mình tiếc quá. Bạn đã cố gắng nhiều như vậy, buồn là phải rồi. Có mình ở đây nghe bạn nè.",
           "numbers": "Tổng cộng là 65.000 đồng. Còn số cấp cứu là 115 nghen."},
    "en": {"greeting": "Hi there! I'm Mai. What's been happening with you today?",
           "sad": "Oh no, I'm really sorry. That's a rotten feeling, especially on the same day.",
           "numbers": "That's $65.50 in total. And the emergency number is 911."},
    "ja": {"greeting": "こんにちは！私はマイだよ、よろしくね。あなたのことは、なんて呼んだらいい？",
           "sad": "そっか、落ちちゃったんだね。それは落ち込むよ、頑張ってきたぶん、なおさら悔しいよね。",
           "numbers": "全部で4300円だよ。救急車は119番に電話してね。"},
}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="VCP2")
    ap.add_argument("--voice-ref", type=Path, default=Path("private/voice/mai.wav"))
    ap.add_argument("--voice-device", default="cuda")
    ap.add_argument("--out", type=Path, default=Path("private/voice/samples"))
    ap.add_argument("--lang", nargs="+", choices=list(LINES), default=list(LINES))
    a = ap.parse_args()
    import soundfile as sf

    voice = ModelVoice(a.voice, a.voice_ref, a.voice_device)
    a.out.mkdir(parents=True, exist_ok=True)
    try:
        for lang in a.lang:
            for name, text in LINES[lang].items():
                start, first, pcm = time.monotonic(), None, b""
                async for chunk in voice.speak(spoken(text, lang), lang):
                    first = first or time.monotonic() - start
                    pcm += chunk
                took, seconds = time.monotonic() - start, len(pcm) / 2 / voice.sample_rate
                sf.write(a.out / f"{lang}_{name}.wav", np.frombuffer(pcm, "<i2"), voice.sample_rate)
                print(f"{lang}_{name}: {seconds:.1f} s of audio, first sound after {first:.2f} s, "
                      f"{took / seconds:.2f} s of work per second", flush=True)
    finally:
        voice.close()


if __name__ == "__main__":
    asyncio.run(main())
