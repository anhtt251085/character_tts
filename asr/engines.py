"""Speech recognisers behind one call: transcribe(wav, lang) -> text.

`wav` is mono float32 at 16 kHz; `lang` is vi, en or ja. The benchmark and the
live loop share these, so what is measured is what runs.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

SR = 16000
WHISPER = {
    "whisper-large-v3": ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478"),
    "whisper-turbo": ("deepdml/faster-whisper-large-v3-turbo-ct2", "4df90f75321148c3a29a9e2351b7ddf8f5b115a8"),
}
TINY_COMMIT = "8bdecc4d2bdd3eb53f3c7961372f8b102ea86dd0"
TINY_PACK = {"vi": "vi", "ja": "ja", "en": "en-es-it-pt"}


class Whisper:
    def __init__(self, name, device):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download

        repo, revision = WHISPER[name]
        self.version = f"{repo}@{revision}"
        self.model = WhisperModel(snapshot_download(repo, revision=revision), device=device,
                                  compute_type="float16" if device == "cuda" else "int8")

    def transcribe(self, wav, lang):
        segments, _ = self.model.transcribe(wav, language=lang, beam_size=5, temperature=0.0,
                                            condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments)


class Cohere:
    def __init__(self, name, device):
        from bench.score import CohereTranscriber

        self.model = CohereTranscriber(device)
        self.version = self.model.name

    def transcribe(self, wav, lang):
        return self.model.transcribe(wav, lang)


class TinyAsr:
    """Runs asr/tinyasr_runner as a separate process. GPL-3.0: internal tests only
    until counsel clears it. Always on the CPU."""

    def __init__(self, name, device, work=".work"):
        root = Path(work).resolve() / "tinyasr"
        self.version = f"dkaraush/tinyasr@{TINY_COMMIT}"
        self.root, self.runners = root, {}

    def runner(self, lang):
        if lang not in self.runners:
            models = self.root / "repo" / "models"
            self.runners[lang] = subprocess.Popen(
                [self.root / "target/release/tinyasr_runner", models / f"{TINY_PACK[lang]}.tzf",
                 models / "silero_vad.onnx", lang],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self.runners[lang]

    def transcribe(self, wav, lang):
        p = self.runner(lang)
        pcm = np.asarray(wav, dtype="<f4").tobytes()
        p.stdin.write(len(pcm).to_bytes(4, "little") + pcm)
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"tinyasr runner exited with {p.wait()}")
        return json.loads(line)


ENGINES = {**dict.fromkeys(WHISPER, Whisper), "cohere": Cohere, "tinyasr": TinyAsr}


def load(name, device="cpu"):
    engine = ENGINES[name](name, device)
    for lang in ("vi", "en", "ja"):  # warm up, so the first real call is not slower
        engine.transcribe(np.zeros(SR, dtype=np.float32), lang)
    return engine
