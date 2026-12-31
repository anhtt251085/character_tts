"""Invent the character's voice from a description. It copies no real person.

    .work/envs/vcp2/bin/python -m live.make_voice --device cuda

Writes private/voice/mai.wav, which live.server --voice VCP2 then copies. Change the
description or --seed until the voice fits the character, and keep that file: the same
seed may give another voice on other hardware.
"""
import argparse
from pathlib import Path

from bench.adapters import get_adapter
from bench.adapters.base import Request
from bench.io import load_config
from bench.registry import paths

VOICE = "A young adult woman, warm, curious and playful, natural conversational voice"
TEXT = {"en": ("Hi, it's so good to hear from you! It's been raining here all afternoon, so I made some tea "
        "and put on my favorite song. How was your day?"),
        "vi": ("Dạ, chào bạn. Mình là Mai. Chiều nay trời mưa lất phất, mình pha một bình trà rồi ngồi nghe nhạc. "
               "Còn bạn, hôm nay của bạn ra sao?")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=VOICE)
    ap.add_argument("--lang", choices=list(TEXT), default="en", help="a voice copies the accent of its recording")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("private/voice/mai.wav"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import soundfile as sf

    adapter = get_adapter("vcp2")(settings=load_config("settings")["vcp2"], device=a.device, **paths("VCP2", ".work"))
    adapter.load()
    audio = adapter.synthesize(Request(f"({a.voice}){TEXT[a.lang]}", a.lang, seed=a.seed), None)
    audio = audio * 0.7 / abs(audio).max()  # the model speaks as loudly as its reference, and left alone it is quiet
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(a.out, audio, adapter.sample_rate, subtype="PCM_24")
    print("wrote", a.out, round(len(audio) / adapter.sample_rate, 1), "s")


if __name__ == "__main__":
    main()
