"""Compare speech recognisers for the character's voice input.

    python -m asr.bench data --fleurs .work/fleurs --out private/asr/clips.jsonl
    python -m asr.bench run whisper-turbo --clips private/asr/clips.jsonl --out private/asr/runs
    python -m asr.bench report private/asr/runs --out reports/asr.md

`data` takes read sentences from the FLEURS test split (CC BY 4.0, real people,
used here for recognition only, never as voices to clone). Sentences with digits
are skipped: "3" and "three" would count as errors although both are right.
Each clip also gets a copy with other FLEURS speakers talking underneath, and a few
clips hold no speech at all, because recognisers can invent words for them.
"""
import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from bench.io import read_jsonl, write_jsonl
from bench.metrics.text import edit_distance, normalize

from .engines import ENGINES, SR, load

LOCALES = {"vi": "vi_vn", "en": "en_us", "ja": "ja_jp"}
CONDITIONS = ["clean", "babble", "no_speech"]
BABBLE_SNR_DB = 10


def read_wav(path):
    import soundfile as sf

    wav, sr = sf.read(path, dtype="float32")
    assert sr == SR and wav.ndim == 1, path
    return wav


def mix(wav, noise, snr_db):
    noise = np.resize(noise, wav.shape)
    gain = np.sqrt((wav ** 2).mean() / ((noise ** 2).mean() * 10 ** (snr_db / 10)))
    out = wav + gain * noise
    return out / max(1.0, np.abs(out).max())


def data(fleurs, out, per_lang, seed=0):
    import soundfile as sf

    rng, rows = np.random.default_rng(seed), []
    audio = out.parent / "audio"
    audio.mkdir(parents=True, exist_ok=True)

    def save(clip_id, wav, **fields):
        sf.write(audio / f"{clip_id}.wav", wav, SR, subtype="PCM_16")
        rows.append({"clip_id": clip_id, "path": f"audio/{clip_id}.wav", "seconds": round(len(wav) / SR, 2), **fields})

    for lang, locale in LOCALES.items():
        with open(fleurs / locale / "test.tsv", encoding="utf-8") as f:
            table = list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
        by_sentence = {}
        for r in (table[i] for i in rng.permutation(len(table))):
            if not any(c.isdigit() for c in r[2]):
                by_sentence.setdefault(r[0], r)
        picked = list(by_sentence.values())
        if len(picked) < per_lang + 4:
            raise ValueError(f"{lang}: only {len(picked)} usable sentences")
        wavs = [read_wav(fleurs / locale / "test" / r[1]) for r in picked[:per_lang + 4]]
        talkers = [w / np.sqrt((w ** 2).mean()) for w in wavs[per_lang:]]  # none of them is a test clip
        babble = sum(np.resize(t, max(map(len, talkers))) for t in talkers)
        for i, (r, wav) in enumerate(zip(picked[:per_lang], wavs)):
            for condition, x in (("clean", wav), ("babble", mix(wav, babble, BABBLE_SNR_DB))):
                save(f"{lang}_{i:03d}_{condition}", x, lang=lang, condition=condition, sentence=r[0], text=r[2])
        t = np.arange(3 * SR) / SR
        for name, x in (("silence", np.zeros_like(t)), ("hiss", rng.normal(0, 0.01, t.size)),
                        ("hum", 0.05 * np.sin(2 * np.pi * 120 * t)),
                        ("clicks", np.where(rng.random(t.size) < 1e-4, 0.5, 0.0))):
            save(f"{lang}_{name}", x.astype(np.float32), lang=lang, condition="no_speech", sentence=name, text="")
    write_jsonl(out, rows)
    print(len(rows), "clips ->", out)


def run(name, clips, out, device, conditions):
    rows, base = [r for r in read_jsonl(clips) if r["condition"] in conditions], clips.parent
    t = time.perf_counter()
    engine = load(name, device)
    print(f"{name}: loaded in {time.perf_counter() - t:.0f}s", flush=True)
    for i, row in enumerate(rows, 1):
        wav = read_wav(base / row["path"])
        t = time.perf_counter()
        try:
            row["hyp"], row["status"] = engine.transcribe(wav, row["lang"]), "ok"
        except Exception as e:  # a crash is a result: it scores as a missed clip
            row["hyp"], row["status"], row["error"] = "", "error", repr(e)
        row["wall_s"] = round(time.perf_counter() - t, 3)
        row.update(engine=name, version=engine.version, device=device)
        if i % 20 == 0:
            print(f"{name}: {i}/{len(rows)}", flush=True)
    write_jsonl(out / f"{name}.jsonl", rows)
    print(name, "done", flush=True)


def counts(row, unit):
    ref, hyp = normalize(row["text"], row["lang"]), normalize(row["hyp"], row["lang"])
    if unit == "word":
        ref, hyp = ref.split(), hyp.split()
    return edit_distance(ref, hyp), len(ref)


def corpus_error(rows, unit, draws=2000):
    """Total errors over total units, with a 95% bootstrap interval over clips."""
    n = np.array([counts(r, unit) for r in rows], dtype=float)
    idx = np.random.default_rng(0).integers(0, len(n), (draws, len(n)))
    boot = n[idx].sum(axis=1)
    lo, hi = np.percentile(boot[:, 0] / boot[:, 1], [2.5, 97.5])
    return n[:, 0].sum() / n[:, 1].sum(), lo, hi


def report(runs):
    lines = ["| Engine | Lang | Clips | Clean error (95% CI) | Clean CER | Babble error (95% CI) | Words invented on no speech |",
             "|---|---|---|---|---|---|---|"]
    speed, failures = [], []

    def pct(rows, unit, interval=True):
        if not rows:
            return "not run"
        mean, lo, hi = (100 * v for v in corpus_error(rows, unit))
        return f"{mean:.1f}%" + (f" [{lo:.1f}, {hi:.1f}]" if interval else "")

    for path in sorted(Path(runs).glob("*.jsonl")):
        rows = read_jsonl(path)
        groups = defaultdict(list)
        for r in rows:
            groups[r["lang"], r["condition"]].append(r)
            if r["status"] != "ok":
                failures.append(f"- {r['engine']} {r['clip_id']}: {r['error']}")
        for lang in LOCALES:
            clean, unit = groups[lang, "clean"], "char" if lang == "ja" else "word"
            quiet = groups[lang, "no_speech"]
            invented = sum(bool(normalize(r["hyp"], lang)) for r in quiet)
            lines.append(f"| {rows[0]['engine']} | {lang} | {len(clean)} | {pct(clean, unit)} "
                         f"| {pct(clean, 'char', False)} | {pct(groups[lang, 'babble'], unit)} "
                         f"| {invented}/{len(quiet)} |")
        speech = [r for r in rows if r["condition"] != "no_speech"]
        speed.append(f"| {rows[0]['engine']} | {rows[0]['device']} "
                     f"| {sum(r['wall_s'] for r in speech) / sum(r['seconds'] for r in speech):.2f} |")
    return "\n".join(lines + ["", "Error counts words for EN, syllables for VI and characters for JA.", "",
                              "| Engine | Device | Seconds of work per second of audio |", "|---|---|---|", *speed,
                              "", "**Failures**", "", *(failures or ["None."])]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--fleurs", type=Path, required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--per-lang", type=int, default=40)
    r = sub.add_parser("run")
    r.add_argument("engines", nargs="+", choices=list(ENGINES))
    r.add_argument("--clips", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    p = sub.add_parser("report")
    p.add_argument("runs", type=Path)
    p.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.cmd == "data":
        data(a.fleurs, a.out, a.per_lang)
    elif a.cmd == "run":
        for name in a.engines:
            run(name, a.clips, a.out, a.device, a.conditions)
    else:
        text = report(a.runs)
        if a.out:
            a.out.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
