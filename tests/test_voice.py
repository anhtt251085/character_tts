"""ModelVoice and its worker over real pipes, with a stand-in for the TTS model."""
import asyncio
import sys
import textwrap

import pytest

from live.voice import ModelVoice, VoiceError
from live.voice_worker import references

WORKER = textwrap.dedent("""
    import json, os, sys, time
    import numpy as np
    from live.voice_worker import serve, HEAD
    out = os.fdopen(os.dup(1), "wb")
    def send(kind, n, data=b""):
        out.write(HEAD.pack(kind, n, len(data)) + data); out.flush()
    class Fake:
        def stream(self, req, ref):
            if req.text == "fail": raise ValueError("bad text")
            if req.text == "die": os._exit(1)
            for i in range(200 if req.text == "long" else 3):
                time.sleep(0.01)
                yield np.full((100, 2), 0.5, np.float32)
    send(b"R", 0, json.dumps({"sample_rate": 48000}).encode())
    serve(Fake(), {"en": None}, sys.stdin, send)
""")


def with_voice(test):
    voice = ModelVoice("fake", "none", command=[sys.executable, "-c", WORKER])
    try:
        return asyncio.run(asyncio.wait_for(test(voice), 20))
    finally:
        voice.close()


async def collect(voice, text):
    return [c async for c in voice.speak(text, "en")]


def test_audio_streams_as_mono_pcm_and_conversations_do_not_mix():
    async def test(v):
        assert v.sample_rate == 48000
        a, b = await asyncio.gather(collect(v, "one"), collect(v, "two"))
        assert [len(c) for c in a] == [len(c) for c in b] == [200] * 3
        assert int.from_bytes(a[0][:2], "little", signed=True) == 16383

    with_voice(test)


def test_an_interruption_stops_the_model_so_the_next_sentence_starts_at_once():
    async def test(v):
        speech = v.speak("long", "en")  # two seconds of work
        await anext(speech)
        await speech.aclose()
        start = asyncio.get_running_loop().time()
        assert len(await collect(v, "next")) == 3
        assert asyncio.get_running_loop().time() - start < 1

    with_voice(test)


def test_failures_are_reported_and_a_dead_worker_does_not_hang():
    async def test(v):
        with pytest.raises(VoiceError, match="bad text"):
            await collect(v, "fail")
        assert len(await collect(v, "ok")) == 3
        for _ in range(2):
            with pytest.raises(VoiceError, match="stopped"):
                await collect(v, "die")

    with_voice(test)


def test_a_language_can_have_its_own_recording(tmp_path):
    main, vi = tmp_path / "mai.wav", tmp_path / "mai.vi.wav"
    vi.touch()
    assert references(main) == {"vi": str(vi), "en": str(main), "ja": str(main)}
