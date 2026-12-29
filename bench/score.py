"""Add automatic diagnostics to finished runs, inside the scoring venv.

    .work/envs/score/bin/python -m bench.score --cases private/cases_e0.jsonl private/runs/E0_*

Writes scores.jsonl beside each results.jsonl. ASR error and encoder cosine are
diagnostics; human listening decides quality and identity (spec section 7).
"""
import argparse
from pathlib import Path

import numpy as np

from .io import read_jsonl, write_jsonl
from .metrics.audio import audio_checks
from .metrics.text import best_error

ASR = ("Systran/faster-whisper-large-v3", "edaa852ec7e145841d8ffdb056a99866b5f0a478")
# Second, independent recogniser: an error both report is more likely in the audio.
ASR2 = ("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201")
# No candidate conditions on this encoder.
ENCODER = ("speechbrain/spkrec-ecapa-voxceleb", "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286")


def load_mono(path, sr=16000):
    import librosa

    return librosa.load(path, sr=sr, mono=True)[0]


class CohereTranscriber:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.name = "@".join(ASR2)
        self.processor = AutoProcessor.from_pretrained(ASR2[0], revision=ASR2[1])
        dtype = "auto" if device == "cuda" else torch.float32
        model = AutoModelForSpeechSeq2Seq.from_pretrained(ASR2[0], revision=ASR2[1], dtype=dtype)
        self.model = model.to(device).eval()

    def transcribe(self, wav, lang):
        import torch

        # Verbatim keeps repeated words, which "clean" would hide as if the voice never said them.
        inputs = self.processor.apply_transcription_request(wav, language=lang, transcript_mode="verbatim")
        inputs = inputs.to(self.model.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs)
        return self.processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0].strip()


class Scorer:
    def __init__(self, device, asr_model=None):
        from faster_whisper import WhisperModel
        from huggingface_hub import snapshot_download
        from speechbrain.inference.speaker import EncoderClassifier

        path = asr_model or snapshot_download(ASR[0], revision=ASR[1])
        self.asr_name = asr_model or "@".join(ASR)
        self.asr = WhisperModel(path, device=device, compute_type="float16" if device == "cuda" else "int8")
        enc = snapshot_download(ENCODER[0], revision=ENCODER[1])
        self.encoder = EncoderClassifier.from_hparams(
            enc, savedir=enc, overrides={"pretrained_path": enc}, run_opts={"device": device}
        )
        self.asr2 = CohereTranscriber(device)
        self.cache = {}

    def transcribe(self, wav, lang):
        segments, _ = self.asr.transcribe(wav, language=lang, beam_size=5, temperature=0.0, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segments)

    def embed(self, wav):
        import torch

        e = self.encoder.encode_batch(torch.from_numpy(wav)[None]).squeeze().cpu().numpy()
        return e / np.linalg.norm(e)

    def score(self, row, case, run):
        import soundfile as sf

        x, sr = sf.read(run / row["wav"], dtype="float32")
        wav = load_mono(run / row["wav"])
        ref = case["reference_audio"]
        if ref not in self.cache:
            self.cache[ref] = self.embed(load_mono(ref))
        hyp = self.transcribe(wav, case["lang"])
        hyp2 = self.asr2.transcribe(wav, case["lang"])
        return {
            "asr_text": hyp,
            "asr_error": round(best_error(case, hyp), 4),
            "cer": round(best_error(case, hyp, "char"), 4),
            "asr2_text": hyp2,
            "asr2_error": round(best_error(case, hyp2), 4),
            "cer2": round(best_error(case, hyp2, "char"), 4),
            "ref_cosine": round(float(self.embed(wav) @ self.cache[ref]), 4),
            **audio_checks(x, sr),
            "scorers": {"asr": self.asr_name, "asr2": self.asr2.name, "encoder": "@".join(ENCODER)},
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--asr-model", help="override the pinned Whisper; recorded in every row")
    a = ap.parse_args()
    cases = {c["case_id"]: c for c in read_jsonl(a.cases)}
    scorer = Scorer(a.device, a.asr_model)
    for run in a.runs:
        rows = read_jsonl(run / "results.jsonl")
        for row in rows:
            if row["status"] == "ok":
                row.update(scorer.score(row, cases[row["case_id"]], run))
        write_jsonl(run / "scores.jsonl", rows)
        print("scored", run)


if __name__ == "__main__":
    main()
