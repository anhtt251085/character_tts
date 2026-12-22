"""Run one candidate over a case list, inside that candidate's own venv.

    .work/envs/vcp2/bin/python -m bench.run VCP2 --cases private/cases_e0.jsonl --out private/runs/E0_VCP2

Every scheduled case produces a row, failures included. There are no retries.
"""
import argparse
import os
import platform
import re
import resource
import signal
import time
import traceback
from pathlib import Path

import numpy as np

from .adapters import get_adapter
from .adapters.base import Reference, Request, Unsupported
from .io import load_config, read_jsonl, sha256
from .registry import paths

NOT_SENT = ("spoken_text", "critical_units", "allowed_variants")  # kept out of result rows


class CaseTimeout(Exception):
    pass


def _alarm(*_):
    raise CaseTimeout


def first_audible(chunk, threshold=1e-3):
    return chunk.size > 0 and float(np.abs(chunk).max()) > threshold


def failure_class(e):
    if isinstance(e, Unsupported):
        return "unsupported"
    if isinstance(e, CaseTimeout):
        return "timeout"
    if isinstance(e, MemoryError) or "out of memory" in str(e).lower():
        return "oom"
    if isinstance(e, (ValueError, FileNotFoundError)):
        return "invalid_input"
    return "error"


def peak_memory(cuda):
    out = {"peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}
    if cuda:
        import torch

        out["peak_vram_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        out["peak_vram_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return out


def generate(adapter, req, ref, stream, cuda):
    """Return (audio, ttfa seconds or None, wall seconds). Decode is included."""
    def sync():
        if cuda:
            import torch

            torch.cuda.synchronize()

    sync()
    start, ttfa = time.perf_counter(), None
    if stream:
        chunks = []
        for chunk in adapter.stream(req, ref):
            if ttfa is None and first_audible(chunk):
                ttfa = time.perf_counter() - start
            chunks.append(chunk)
        audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    else:
        audio = adapter.synthesize(req, ref)
    sync()
    return audio, ttfa, time.perf_counter() - start


def run_case(adapter, spec, case, a, cache, out):
    import soundfile as sf

    row = {k: v for k, v in case.items() if k not in NOT_SENT}
    row.update(model=spec["id"], mode="stream" if a.stream else "full", retries=0,
               text_track="spoken" if a.spoken_text else "raw")
    if case["lang"] not in spec["locales"]:
        return {**row, "status": "unsupported", "error": "locale not listed by the model card"}
    signal.alarm(a.timeout)
    try:
        ref = Reference(case["reference_audio"], case.get("reference_text"))
        key = case["reference_sha256"]
        if key not in cache:
            t = time.perf_counter()
            cache[key] = adapter.prepare_reference(ref), time.perf_counter() - t
        prepared, row["enroll_s"] = cache[key]
        text = case["spoken_text"] if a.spoken_text else case["text"]
        req = Request(text, case["lang"], case["style"], case["request_seed"], not a.audio_only)
        audio, ttfa, wall = generate(adapter, req, prepared, a.stream, a.device.startswith("cuda"))
        seconds = len(audio) / adapter.sample_rate
        row.update(
            ref_text_allowed=not a.audio_only, ref_text_supported=adapter.uses_ref_text,
            style_supported=spec["style"], style_applied=bool(adapter.style_text(req)),
            wall_s=round(wall, 3), audio_s=round(seconds, 3), sample_rate=adapter.sample_rate,
            rtf=round(wall / seconds, 3) if seconds else None,
            ttfa_ms=round(ttfa * 1000, 1) if ttfa is not None else None,
        )
        if not first_audible(audio) or not np.isfinite(audio).all():
            return {**row, "status": "malformed", "error": "empty, silent or non-finite audio"}
        wav = out / "wav" / f"{case['case_id']}.wav"
        sf.write(wav, audio, adapter.sample_rate, subtype="FLOAT")
        return {**row, "status": "ok", "wav": str(wav.relative_to(out)), "output_sha256": sha256(wav)}
    except (Exception, CaseTimeout) as e:
        traceback.print_exc()
        return {**row, "status": failure_class(e), "error": f"{type(e).__name__}: {e}"[:500]}
    finally:
        signal.alarm(0)


def environment(device):
    import torch
    from importlib.metadata import distributions

    gpu = {}
    if device.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        gpu = {"gpu": p.name, "gpu_memory_gb": round(p.total_memory / 2**30, 1), "cuda": torch.version.cuda}
    cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())
    return {
        "platform": platform.platform(), "python": platform.python_version(), "cpu": cpu and cpu[1],
        "cpu_count": os.cpu_count(), **gpu,
        "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions())),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=".work")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stream", action="store_true", help="use native streaming and record time to first audible audio")
    ap.add_argument("--audio-only", action="store_true", help="withhold reference transcripts from every model")
    ap.add_argument("--spoken-text", action="store_true", help="send the normalized spoken form, to isolate the text front end")
    ap.add_argument("--timeout", type=int, default=300, help="seconds per case")
    ap.add_argument("--only", help="regex on case_id")
    a = ap.parse_args()

    import json

    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    spec = {"id": a.model, **load_config("candidates")[a.model]}
    if not spec["adapter"]:
        raise SystemExit(f"{a.model} is registered but has no adapter")
    settings = load_config("settings")[spec["adapter"]]
    out = Path(a.out)
    if (out / "results.jsonl").exists():
        raise SystemExit(f"{out} already holds results; use a new run folder")
    (out / "wav").mkdir(parents=True, exist_ok=True)
    cases = [c for c in read_jsonl(a.cases) if not a.only or re.search(a.only, c["case_id"])]
    config = {
        "model": spec, "settings": settings, "args": vars(a), "cases_sha256": sha256(a.cases),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "environment": environment(a.device),
        "failure_policy": "one attempt per case; failures stay in the denominator",
    }

    signal.signal(signal.SIGALRM, _alarm)
    adapter = get_adapter(spec["adapter"])(settings=settings, device=a.device, **paths(a.model, a.work))
    t = time.perf_counter()
    adapter.load()
    config["load_s"] = round(time.perf_counter() - t, 1)
    config["sample_rate"] = adapter.sample_rate
    (out / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")

    cache = {}
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for i, case in enumerate(cases, 1):
            row = run_case(adapter, spec, case, a, cache, out)
            row.update(peak_memory(a.device.startswith("cuda")))
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(cases)}] {row['case_id']} {row['status']} rtf={row.get('rtf')} ttfa={row.get('ttfa_ms')}", flush=True)


if __name__ == "__main__":
    main()
