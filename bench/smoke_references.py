"""Make synthetic references for a smoke run, before consented audio exists.

    .work/envs/vcp2/bin/python -m bench.smoke_references --out private/smoke --device cuda

Voices come from VoxCPM2's text-described voice design, so no real person is
cloned. They only prove that code runs: VCP2 is being fed its own output, so
identity and quality numbers on them must not be used to compare models.
"""
import argparse
from pathlib import Path

from .adapters import get_adapter
from .adapters.base import Request
from .io import load_config, write_jsonl
from .registry import paths

VOICE = "(A young adult woman, clear and natural conversational voice)"
TEXT = {
    "vi": "Chiều nay trời mát, mình đi bộ dọc bờ sông rồi ghé quán quen uống một ly trà nóng.",
    "en": "The rain stopped after lunch, so I walked along the river and picked up some bread on the way home.",
    "ja": "昨日は友達と公園を散歩して、帰りに小さな喫茶店で温かいお茶を飲みました。",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", default=".work")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import soundfile as sf

    adapter = get_adapter("vcp2")(settings=load_config("settings")["vcp2"], device=a.device, **paths("VCP2", a.work))
    adapter.load()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for lang, text in TEXT.items():
        audio = adapter.synthesize(Request(VOICE + text, lang, seed=7), None)
        sf.write(a.out / f"{lang}.wav", audio, adapter.sample_rate, subtype="PCM_24")
        rows.append({
            "reference_group": f"smoke_{lang}", "speaker_id": f"SYNTH_{lang.upper()}", "lang": lang,
            # Nominal slot in the case builder; the true length is actual_seconds.
            "seconds": 10, "actual_seconds": round(len(audio) / adapter.sample_rate, 2), "condition": "clean",
            "path": f"{lang}.wav", "text": text, "session_id": "synthetic", "rights_id": "synthetic-no-person", "split": "dev",
        })
        print(lang, rows[-1]["actual_seconds"], "s")
    write_jsonl(a.out / "references.jsonl", rows)


if __name__ == "__main__":
    main()
