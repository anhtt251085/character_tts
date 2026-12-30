"""Talk to the character in a browser.

    python -m live.server --asr whisper-turbo --device cuda

Then open http://localhost:8765. Browsers allow the microphone only on localhost or
HTTPS, so reach a remote GPU host with `ssh -L 8765:localhost:8765 HOST`.
Audio is never saved. private/live/turns.jsonl keeps timings only, no words.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from asr.engines import ENGINES, load

from .brain import ScriptedBrain
from .session import Session
from .turns import SR
from .voice import EspeakVoice

HERE = Path(__file__).parent


def make_vad():
    """Fresh detector per conversation: it keeps state between frames."""
    import torch
    from silero_vad import load_silero_vad

    model = load_silero_vad(onnx=True)
    return lambda frame: model(torch.from_numpy(frame.copy()), SR).item()


def make_app(engine, brain, voice, log_path, vad=make_vad):
    busy = asyncio.Lock()  # one recogniser, so one clip at a time across conversations

    async def transcribe(audio, lang):
        wanted = True

        async def job():
            async with busy:
                if wanted:
                    return await asyncio.to_thread(engine.transcribe, audio, lang)

        try:
            # A running model cannot be stopped. On cancel it finishes unheard, holding
            # the lock, while the conversation carries on; a queued clip is skipped.
            return await asyncio.shield(asyncio.ensure_future(job()))
        except asyncio.CancelledError:
            wanted = False
            raise

    def log(row):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"at": round(time.time(), 3), **row}) + "\n")

    async def page(request):
        return web.FileResponse(HERE / "index.html")

    async def talk(request):
        # Another website must not be able to open this socket from the user's browser.
        if urlsplit(request.headers.get("Origin", "")).netloc != request.host:
            raise web.HTTPForbidden(text="wrong origin")
        ws = web.WebSocketResponse(max_msg_size=1 << 20, heartbeat=20)
        await ws.prepare(request)

        async def send(msg):
            if not ws.closed:
                await ws.send_json(msg)

        async def send_audio(turn, pcm):
            if not ws.closed:
                await ws.send_bytes(turn.to_bytes(4, "little") + pcm)

        session = Session(vad=await asyncio.to_thread(vad), transcribe=transcribe, brain=brain, voice=voice, send=send,
                          send_audio=send_audio, log=log)
        await send({"type": "ready", "sample_rate": voice.sample_rate})
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    await session.feed(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    await session.client(json.loads(msg.data))
        finally:
            await session.close()
        return ws

    app = web.Application()
    app.add_routes([web.get("/", page), web.get("/ws", talk)])
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", choices=list(ENGINES), default="whisper-turbo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--log", type=Path, default=Path("private/live/turns.jsonl"))
    a = ap.parse_args()
    make_vad()  # the first load is slow; do it before anyone connects
    app = make_app(load(a.asr, a.device), ScriptedBrain(), EspeakVoice(), a.log)
    web.run_app(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
