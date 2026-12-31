"""ClaudeBrain against a local stand-in for the API, through the real SDK."""
import asyncio
import json

import pytest

anthropic = pytest.importorskip("anthropic")  # in the live environment only
from aiohttp import web

from bench.io import read_jsonl
from live.brain_check import CASES, check, problems
from live.claude_brain import DECLINED, BrainError, ClaudeBrain, to_messages


def events(texts, stop="end_turn"):
    usage = {"input_tokens": 9, "output_tokens": 1, "cache_read_input_tokens": 700, "cache_creation_input_tokens": 0}
    yield {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "model": "served",
                                                "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}}
    yield {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}
    for t in texts:
        yield {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}
    yield {"type": "content_block_stop", "index": 0}
    yield {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 5}}
    yield {"type": "message_stop"}


def with_api(test, *, texts=("Hi. ", "How are you?"), stop="end_turn", status=200, pause=0.0):
    """Run `test(brain, seen, rows)`; `seen` collects requests and whether the client hung up."""
    async def go():
        seen, rows = {"requests": [], "hung_up": False}, []

        async def handler(request):
            seen["requests"].append((dict(request.headers), await request.json()))
            if status != 200:
                return web.json_response({"type": "error", "error": {"type": "x", "message": "no"}}, status=status)
            r = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await r.prepare(request)
            try:
                for e in events(texts, stop):
                    await r.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
                    await asyncio.sleep(pause)
            except (ConnectionError, asyncio.CancelledError):
                seen["hung_up"] = True
                raise
            return r

        app = web.Application()
        app.router.add_post("/v1/messages", handler)
        runner = web.AppRunner(app, handler_cancellation=True)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        async with anthropic.AsyncAnthropic(api_key="test", base_url=f"http://127.0.0.1:{port}", max_retries=0) as client:
            try:
                return await test(ClaudeBrain(client=client, log=rows.append), seen, rows)
            finally:
                await runner.cleanup()

    return asyncio.run(go())


SAID = [{"role": "user", "text": "Hello"}]


async def collect(brain, lang="en"):
    return "".join([t async for t in brain.reply(SAID, lang)])


def test_reply_streams_and_logs_cost_without_words():
    async def test(brain, seen, rows):
        assert await collect(brain, "vi") == "Hi. How are you?"
        headers, body = seen["requests"][0]
        assert body["stream"] and body["fallbacks"] == "default" and body["output_config"] == {"effort": "low"}
        assert "server-side-fallback-2026-07-01" in headers["anthropic-beta"]
        assert "Speak Vietnamese" in body["system"][0]["text"] and body["system"][0]["cache_control"] and body["messages"] == [{"role": "user", "content": "Hello"}]
        assert rows[0]["cache_read"] == 700 and rows[0]["model"] == "served" and "Hi" not in str(rows)

    with_api(test)


def test_haiku_is_asked_without_a_fallback_and_the_check_records_timings():
    async def test(brain, seen, rows):
        brain.model = "claude-haiku-5-5"
        report, raw = await check(brain, [{"id": "x", "lang": "en", "user": ["Hi", "And?"], "look_for": "y"}])
        for _, body in seen["requests"]:
            assert "fallbacks" not in body
        assert len(seen["requests"][1][1]["messages"]) == 3
        assert [r["text"] for r in raw] == ["Hi. How are you?"] * 2 and raw[0]["first_sentence_ms"] is not None
        assert "2 replies" in report

    with_api(test)


def test_interrupting_hangs_up_on_the_api():
    async def test(brain, seen, rows):
        reply = brain.reply(SAID, "en")
        assert await anext(reply) == "a"
        await reply.aclose()
        await asyncio.sleep(0.3)
        assert seen["hung_up"] and rows[0]["first_text_ms"] is not None

    with_api(test, texts=["a"] * 200, pause=0.02)


def test_refusal_gets_a_spoken_line_and_errors_are_readable():
    async def refused(brain, seen, rows):
        assert await collect(brain, "ja") == " " + DECLINED["ja"]

    with_api(refused, texts=[], stop="refusal")
    for status, words in ((401, "key was rejected"), (404, "cannot use the model"), (429, "rate limit"), (529, "529")):
        async def failed(brain, seen, rows):
            with pytest.raises(BrainError, match=words):
                await collect(brain)

        with_api(failed, status=status)


def test_a_missing_key_says_what_to_set(monkeypatch, tmp_path):
    for name in ("TLA_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://127.0.0.1:9")
    with pytest.raises(BrainError, match="TLA_ANTHROPIC_API_KEY"):
        asyncio.run(collect(ClaudeBrain()))


def test_unheard_replies_leave_joined_user_turns():
    h = [{"role": "user", "text": "a"}, {"role": "user", "text": "b"}, {"role": "assistant", "text": "c"}]
    assert to_messages(h) == [{"role": "user", "content": "a\nb"}, {"role": "assistant", "content": "c"}]


def test_automatic_checks_catch_unspeakable_or_wrong_language_text():
    assert problems("Mình khoẻ, còn bạn?", "vi") == [] and problems("元気だよ。", "ja") == []
    assert problems("**Hi** there", "en") and problems("It is 5 pm", "en") and problems("Hello!", "vi")
    assert problems("word " * 90, "en") and not problems("word " * 90, "en", long_ok=True)
    assert len({c["id"] for c in read_jsonl(CASES)}) == 30
