"""Runs a TTS model for the live loop, in the model's own environment.

live/voice.py starts this and talks to it over pipes. Requests are JSON lines on stdin:
{"id", "text", "lang"} or {"cancel": id}. Answers are frames on stdout: a kind byte,
the id and the length, then the payload. Kinds: R ready (JSON), A audio (PCM16),
E end of one request, X failed (message). One request runs at a time.
"""
import argparse
import json
import os
import queue
import struct
import sys
import threading

import numpy as np

from bench.adapters import get_adapter
from bench.adapters.base import Reference, Request
from bench.io import load_config
from bench.registry import paths

HEAD = struct.Struct("<cII")


def serve(adapter, ref, lines, send):
    """Read requests on a thread, so a cancel is seen while audio is being made."""
    todo, cancelled = queue.Queue(), set()

    def read():
        for line in lines:
            msg = json.loads(line)
            if "cancel" in msg:
                cancelled.add(msg["cancel"])
            else:
                todo.put(msg)
        todo.put(None)

    threading.Thread(target=read, daemon=True).start()
    while (msg := todo.get()) is not None:
        n = msg["id"]
        try:
            if n not in cancelled:
                # No transcript of the reference: the voice must also speak other languages.
                audio = adapter.stream(Request(msg["text"], msg["lang"], seed=7, use_ref_text=False), ref)
                try:
                    for chunk in audio:
                        if n in cancelled:
                            break
                        mono = np.asarray(chunk, np.float32)
                        mono = mono.mean(axis=1) if mono.ndim == 2 else mono
                        send(b"A", n, (np.clip(mono, -1, 1) * 32767).astype("<i2").tobytes())
                finally:
                    audio.close()
            send(b"E", n)
        except Exception as e:
            send(b"X", n, f"{type(e).__name__}: {e}".encode())
        cancelled.discard(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work", default=".work")
    a = ap.parse_args()
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # anything a library prints must not end up in the audio pipe

    def send(kind, n, data=b""):
        out.write(HEAD.pack(kind, n, len(data)) + data)
        out.flush()

    name = load_config("candidates")[a.model]["adapter"]
    adapter = get_adapter(name)(settings=load_config("settings")[name], device=a.device, **paths(a.model, a.work))
    adapter.load()
    ref = adapter.prepare_reference(Reference(a.ref))
    for _ in adapter.stream(Request("Hello.", "en", seed=7, use_ref_text=False), ref):
        pass  # warm up, so the first real reply is not the slow one
    send(b"R", 0, json.dumps({"sample_rate": adapter.sample_rate}).encode())
    serve(adapter, ref, sys.stdin, send)


if __name__ == "__main__":
    main()
