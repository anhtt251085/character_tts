"""Summarise scored runs as Markdown. Reports evidence only; it never ranks.

    python -m bench.report private/runs/E1_* --out reports/e1_summary.md
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .io import read_jsonl
from .metrics.stats import cluster_ci


def cell(rows, key, digits=3):
    rows = [r for r in rows if r.get(key) is not None]
    if not rows:
        return "not measured"
    mean, ci = cluster_ci([r[key] for r in rows], [r["speaker_id"] for r in rows])
    return f"{mean:.{digits}f}" + (f" [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]" if ci else "")


def median(rows, key, digits):
    v = [r[key] for r in rows if r.get(key) is not None]
    return f"{np.median(v):.{digits}f}" if v else "not measured"


def summarise(run_dirs):
    lines = [
        "| Run | Lang | Cases | Completed | Speakers | Whisper error (95% CI) | Cohere error (95% CI) | CER (Whisper) | Reference cosine | RTF p50 | TTFA p50 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    failures = []
    for run in run_dirs:
        path = run / "scores.jsonl"
        rows = read_jsonl(path if path.exists() else run / "results.jsonl")
        for lang in ("vi", "en", "ja"):
            sub = [r for r in rows if r["lang"] == lang]
            if not sub:
                continue
            status = Counter(r["status"] for r in sub)
            if set(status) == {"unsupported"}:
                lines.append(f"| {run.name} | {lang} | {len(sub)} | locale unsupported | | | | | | | |")
                continue
            ok = [r for r in sub if r["status"] == "ok"]
            lines.append(
                f"| {run.name} | {lang} | {len(sub)} | {len(ok)}/{len(sub)} | {len({r['speaker_id'] for r in sub})} "
                f"| {cell(ok, 'asr_error')} | {cell(ok, 'asr2_error')} | {cell(ok, 'cer')} | {cell(ok, 'ref_cosine')} "
                f"| {median(ok, 'rtf', 2)} | {median(ok, 'ttfa_ms', 0)} |"
            )
            failures += [f"- `{run.name}` `{r['case_id']}`: {r['status']}, {r.get('error')}" for r in sub if r["status"] != "ok"]
    return "\n".join(lines + ["", "**Failures**", "", *(failures or ["None."])]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    text = summarise(a.runs)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
