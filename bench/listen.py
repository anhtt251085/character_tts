"""Blind dev listening for stage S1.

    python -m bench.listen build private/runs/E1_* --cases private/cases_e1.jsonl --out private/listen/vi --lang vi
    python -m bench.listen summarise ratings/*.csv --key private/listen/vi.key.json

`build` writes a folder raters open in a browser (index.html plus audio under
opaque names) and a key file beside it. Never give raters the key. Failed cases
have no audio, so read these results together with the completion rate.
"""
import argparse
import csv
import json
import random
import secrets
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import read_jsonl
from .metrics.stats import cluster_ci

SCALES = ("naturalness", "accent", "similarity")


def level(x, target_db=-23.0):
    """Match active-speech level; gain only, so timbre and bandwidth are untouched."""
    power = (x if x.ndim == 1 else x.mean(axis=1)) ** 2
    active = power[power > power.max() * 1e-4]
    gain = 10 ** (target_db / 20) / np.sqrt(active.mean())
    return x * min(gain, 0.99 / np.abs(x).max())


def build(runs, cases, out, lang, variants, seed):
    import soundfile as sf

    if out.exists():
        raise SystemExit(f"{out} exists; ratings may already point at it")
    (out / "audio").mkdir(parents=True)
    cases = {c["case_id"]: c for c in read_jsonl(cases)}
    items, key, refs = [], {}, {}

    def export(src):
        name = secrets.token_hex(6)
        x, sr = sf.read(src, dtype="float32")
        sf.write(out / "audio" / f"{name}.wav", level(x), sr, subtype="PCM_24")
        return name

    for run in runs:
        for r in read_jsonl(run / "results.jsonl"):
            if r["status"] != "ok" or r["lang"] != lang or r["variant"] not in variants:
                continue
            c = cases[r["case_id"]]
            if c["reference_audio"] not in refs:
                refs[c["reference_audio"]] = export(c["reference_audio"])
            item = export(run / r["wav"])
            items.append({"id": item, "ref": refs[c["reference_audio"]], "text": c["text"]})
            key[item] = {"run": run.name, "model": r["model"], "case_id": r["case_id"], "speaker_id": r["speaker_id"], "style": r["style"]}
    if not items:
        raise SystemExit("no finished cases match")
    random.Random(seed).shuffle(items)
    page = (Path(__file__).parent / "listen.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(page.replace("__ITEMS__", json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
    out.with_suffix(".key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"{len(items)} items -> {out}/index.html")


def summarise(files, key):
    key = json.loads(Path(key).read_text())
    by_run, style = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                k = key[row["item"]]
                for s in SCALES:
                    if row[s]:
                        by_run[k["run"]][s].append((float(row[s]), k["speaker_id"]))
                if row["style"]:
                    style[k["run"]].append((float(row["style"] == k["style"]), k["speaker_id"]))
    lines = ["| Run | Ratings | Naturalness | Accent | Similarity | Style recognised (chance 25%) |", "|---|---|---|---|---|---|"]

    def cell(pairs, scale=1, unit=""):
        if not pairs:
            return "not rated"
        mean, ci = cluster_ci([v * scale for v, _ in pairs], [s for _, s in pairs])
        return f"{mean:.2f}{unit}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "")

    for run, scales in sorted(by_run.items()):
        lines.append(f"| {run} | {len(scales['naturalness'])} | " + " | ".join(cell(scales[s]) for s in SCALES) + f" | {cell(style[run], 100, '%')} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("runs", nargs="+", type=Path)
    b.add_argument("--cases", required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--lang", choices=["vi", "en", "ja"], required=True)
    b.add_argument("--variants", nargs="+", default=["ref10"])
    b.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("summarise")
    s.add_argument("ratings", nargs="+")
    s.add_argument("--key", required=True)
    a = ap.parse_args()
    if a.command == "build":
        build(a.runs, a.cases, a.out, a.lang, a.variants, a.seed)
    else:
        print(summarise(a.ratings, a.key))


if __name__ == "__main__":
    main()
