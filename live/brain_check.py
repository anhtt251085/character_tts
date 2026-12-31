"""Run the test conversations against the real LLM and write them out for people to read.

    python -m live.brain_check --out private/live/brain_check.md

Costs a little money: about 30 short calls. The automatic checks catch only plain
mistakes (wrong language, too long, symbols a voice cannot say). Whether the
character is any good is for native speakers to judge.
"""
import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import numpy as np

from bench.io import read_jsonl

from .brain import BrainError, sentences
from .claude_brain import MODEL, ClaudeBrain

CASES = Path(__file__).with_name("brain_cases.jsonl")
UNSPEAKABLE = re.compile(r"[*#_`|\[\]<>]|https?:|^\s*[-•]\s|\d|[\U0001F300-\U0001FAFF☀-➿]", re.M)
VI = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)
JA = re.compile(r"[\u3040-\u30ff]")


def problems(text, lang, long_ok=False):
    found = []
    if not text.strip():
        return ["empty"]
    spoken = "ja" if JA.search(text) else "vi" if VI.search(text) else "en"
    if spoken != lang:
        found.append(f"looks like {spoken}")
    if m := UNSPEAKABLE.search(text):
        found.append(f"not speakable: {m[0]!r}")
    size, limit = (len(text), 160) if lang == "ja" else (len(text.split()), 80)
    if size > limit and not long_ok:
        found.append(f"long ({size})")
    return found


async def answer(brain, history, lang):
    """The whole reply, and when its first sentence was ready for the voice (ms)."""
    pieces, start, ready = [], time.monotonic(), None

    async def tee():
        async for p in brain.reply(history, lang):
            pieces.append(p)
            yield p

    async for _ in sentences(tee()):
        ready = ready or round(1000 * (time.monotonic() - start))
    return "".join(pieces).strip(), ready


async def check(brain, cases):
    out, waits, raw = [], [], []
    brain.log = lambda row: waits.append(row)
    for c in cases:
        history, lines, bad = [dict(h) for h in c.get("history", [])], [], []
        for said in c["user"]:
            history.append({"role": "user", "text": said})
            text, ready = await answer(brain, history, c["lang"])
            raw.append({"id": c["id"], "said": said, "text": text, "first_sentence_ms": ready, **waits[-1]})
            history.append({"role": "assistant", "text": text})
            bad += problems(text, c["lang"], c.get("long_ok"))
            lines += [f"> {said}", "", text, ""]
        out += [f"## {c['id']}", "", f"Look for: {c['look_for']}", "", *lines,
                f"Automatic checks: {'; '.join(bad) or 'fine'}", ""]
        print(c["id"], "; ".join(bad) or "fine", flush=True)
    first = [w["first_text_ms"] for w in waits if w["first_text_ms"] is not None]
    total = {k: sum(w.get(k) or 0 for w in waits) for k in ("in", "cache_read", "cache_write", "out")}
    ready = [r["first_sentence_ms"] for r in raw if r["first_sentence_ms"] is not None]
    head = [f"# Brain check: {brain.model}", "",
            f"{len(waits)} replies. First words after {np.median(first):.0f} ms (median), "
            f"{np.percentile(first, 95):.0f} ms (95th percentile). First sentence after {np.median(ready):.0f} ms (median), "
            f"{np.percentile(ready, 95):.0f} ms (95th percentile). Tokens: {total}.", ""]
    print(head[2])
    return "\n".join(head + out), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--only", nargs="+", default=[""], help="case names ending in these, e.g. crisis interrupted")
    ap.add_argument("--out", type=Path, default=Path("private/live/brain_check.md"))
    a = ap.parse_args()
    cases = [c for c in read_jsonl(CASES) if c["id"].endswith(tuple(a.only))]
    try:
        text, raw = asyncio.run(check(ClaudeBrain(a.model), cases))
    except BrainError as e:
        raise SystemExit(f"Stopped: {e}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(text, encoding="utf-8")
    a.out.with_suffix(".jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
