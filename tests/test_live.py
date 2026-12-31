import asyncio

import numpy as np

from bench.io import write_jsonl
from live.brain import sentences
from live.session import Session
from live.turns import FRAME, TurnTaker

SPEECH, QUIET = np.full(FRAME, 8000, "<i2").tobytes(), np.zeros(FRAME, "<i2").tobytes()
END = 19  # 32 ms frames in the 600 ms that close a turn


def feed(taker, frames, talking=False):
    return [e[0] for p in frames if (e := taker.feed(np.zeros(FRAME, np.float32), p, talking))]


def test_short_noise_opens_nothing_and_a_pause_does_not_end_a_turn():
    assert feed(TurnTaker(), [1, 1, 0] * 5) == []
    assert feed(TurnTaker(), [1] * 10 + [0] * (END - 2) + [1] * 10) == ["start"]
    assert feed(TurnTaker(), [1] * 10 + [0] * END) == ["start", "end"]


def test_interrupting_needs_longer_speech_and_keeps_the_first_syllable():
    assert feed(TurnTaker(), [1] * 7, talking=True) == []
    t = TurnTaker()
    frames = [np.full(FRAME, i, np.float32) for i in range(60)]
    audio = [e[1] for i, f in enumerate(frames) if (e := t.feed(f, float(20 <= i < 35), True)) and e[0] == "end"][0]
    assert audio[0] == 10  # speech began at frame 20; 10 frames (320 ms) before it are kept


def test_sentences_split_streams_without_breaking_numbers():
    async def go(text):
        async def pieces():
            for c in text:
                yield c
        return [s async for s in sentences(pieces())]

    assert asyncio.run(go("It is 2.5 kg. Really? Yes")) == ["It is 2.5 kg.", "Really?", "Yes"]
    assert asyncio.run(go("はい。それから、どうなりましたか。")) == ["はい。", "それから、どうなりましたか。"]


class Voice:
    sample_rate = 1000
    closed = 0

    def __init__(self):
        self.texts = []

    async def speak(self, text, lang):
        self.texts.append(text)
        try:
            for _ in range(4):
                yield bytes(500)  # 0.25 s each
                await asyncio.sleep(0.005)
        finally:
            self.closed += 1


class Brain:
    def __init__(self, text="One. Two. Three."):
        self.text, self.seen = text, []

    async def reply(self, history, lang):
        self.seen.append([dict(h) for h in history])
        for w in self.text.split(" "):
            yield w + " "


class Rig:
    """A session with fake parts; the vad calls loud frames speech."""

    def __init__(self, brain=None, transcribe=None):
        self.sent, self.audio, self.rows, self.clips = [], [], [], []
        self.brain, self.voice = brain or Brain(), Voice()

        async def hear(audio, lang):
            self.clips.append(len(audio) / FRAME)
            return f"clip {len(self.clips)}"

        async def send(m):
            self.sent.append(m)

        async def send_audio(turn, pcm):
            self.audio.append(turn)

        self.s = Session(vad=lambda f: float(np.abs(f).max() > 0.1), transcribe=transcribe or hear,
                         brain=self.brain, voice=self.voice, send=send, send_audio=send_audio, log=self.rows.append)

    async def say(self, frames=12, silence=END):
        await self.s.feed(SPEECH * frames + QUIET * silence)

    def kinds(self):
        return [m["type"] for m in self.sent]


def test_the_voice_gets_words_while_the_page_and_the_history_keep_digits():
    async def go():
        r = Rig(Brain("Gọi 115 ngay."))
        await r.say()
        await r.s.task
        return r

    r = asyncio.run(go())
    assert r.voice.texts == ["Gọi một một năm ngay."]
    assert [m["text"] for m in r.sent if m["type"] == "character_text"] == ["Gọi 115 ngay."]
    assert r.s.history[-1]["text"] == "Gọi 115 ngay."


def test_a_full_turn_reports_every_delay():
    async def go():
        r = Rig()
        await r.say()
        await r.s.task
        await r.s.client({"type": "started", "turn": 1})
        await r.s.client({"type": "finished", "turn": 1})
        return r

    r = asyncio.run(go())
    assert r.kinds() == ["listening", "thinking", "user_text"] + ["character_text"] * 3 + ["audio_end", "delay"]
    assert r.rows[0]["outcome"] == "completed" and not r.s.talking
    t = [r.rows[0][k] for k in ("heard", "first_text", "first_audio", "playing")]
    assert t == sorted(t) and t[0] >= 600  # counted from when the user stopped, waiting included
    assert "clip 1" not in str(r.rows)  # the log holds no words


def test_interruption_stops_audio_and_forgets_what_was_not_heard():
    async def go():
        r = Rig()
        await r.say()
        while len(r.audio) < 6:
            await asyncio.sleep(0.001)
        await r.s.feed(SPEECH * 12)
        n = len(r.audio)
        await r.s.client({"type": "stopped", "turn": 1, "played_s": 0.4})
        await asyncio.sleep(0.05)
        assert len(r.audio) == n and r.voice.closed == 2  # nothing more was made or sent
        await r.s.feed(QUIET * END)
        await r.s.task
        return r

    r = asyncio.run(go())
    assert {"type": "stop", "turn": 1, "reason": "interrupted"} in r.sent
    assert r.brain.seen[1] == [{"role": "user", "text": "clip 1"}, {"role": "assistant", "text": "One. …"},
                               {"role": "user", "text": "clip 2"}]
    assert r.audio[-1] == 2
    assert {"type": "heard", "turn": 1, "lines": 1} in r.sent


def test_going_on_after_a_pause_makes_one_longer_turn():
    async def go():
        r = Rig()

        async def slow(audio, lang):
            r.clips.append(len(audio) / FRAME)
            await asyncio.sleep(0.05)
            return "text"

        r.s.transcribe = slow
        await r.say()
        await asyncio.sleep(0.01)
        await r.say()
        await r.s.task
        return r

    r = asyncio.run(go())
    assert r.clips[1] > 1.8 * r.clips[0]
    assert [h["role"] for h in r.brain.seen[0]] == ["user"] and len(r.brain.seen) == 1


def test_noise_without_words_and_failures_leave_the_session_usable():
    async def go():
        answers = iter(["...", RuntimeError("boom"), "hello"])

        async def hear(audio, lang):
            a = next(answers)
            if isinstance(a, Exception):
                raise a
            return a

        r = Rig(transcribe=hear)
        for _ in range(3):
            await r.say()
            await r.s.task
        return r

    r = asyncio.run(go())
    assert [row["outcome"] for row in r.rows] == ["no_words", "error"]
    assert r.kinds().count("audio_end") == 1 and len(r.brain.seen) == 1


def test_asr_report_pools_errors_and_flags_invented_words(tmp_path):
    from asr import bench

    base = dict(engine="x", device="cpu", lang="en", status="ok", wall_s=1, seconds=2)
    write_jsonl(tmp_path / "x.jsonl", [
        {**base, "condition": "clean", "clip_id": "1", "text": "one two three four", "hyp": "one two three four"},
        {**base, "condition": "clean", "clip_id": "2", "text": "yes", "hyp": "no"},
        {**base, "condition": "no_speech", "clip_id": "3", "text": "", "hyp": "Thank you."},
        {**base, "condition": "no_speech", "clip_id": "4", "text": "", "hyp": "..."}])
    line = next(l for l in bench.report(tmp_path).splitlines() if l.startswith("| x | en"))
    assert "| 20.0% [" in line and "| not run |" in line and "| 1/2 |" in line
