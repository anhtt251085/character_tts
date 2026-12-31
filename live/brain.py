"""What the character says: ClaudeBrain (live/claude_brain.py), or fixed lines without a key.

A brain has one method, `reply(history, lang)`: an async generator of text pieces,
as an LLM streams them. `history` is a list of {"role", "text"}, ending with the
user's turn; an assistant entry holds only what the user actually heard. The
generator is closed when the user interrupts, so clean up in `finally`.
"""
import re



class BrainError(RuntimeError):
    """A failure with a message fit to show on the page."""


LINES = {
    "vi": ["Mình nghe rồi nhé. Bạn vừa nói: {text}. Bạn kể thêm cho mình nghe đi!",
           "Ừ, mình hiểu. Bạn vừa nói: {text}. Rồi sao nữa?"],
    "en": ["I heard you. You said: {text}. Tell me more!",
           "Okay, got it. You said: {text}. What happened next?"],
    # Kana only: the placeholder voice cannot read kanji, so it does not repeat the user.
    "ja": ["はい、きこえました。もっと、きかせてください。", "なるほど。それから、どうなりましたか。"],
}


class ScriptedBrain:
    """Fixed lines that repeat what was heard. It understands nothing."""

    async def reply(self, history, lang):
        turn = sum(h["role"] == "user" for h in history) - 1
        line = LINES[lang][turn % len(LINES[lang])].format(text=history[-1]["text"].strip(" .!?。"))
        for piece in re.findall(r"\S+\s*", line):
            yield piece


_END = re.compile(r"[。！？\n]+|(?<=[.!?…])\s+")


async def sentences(pieces):
    """Group streamed text into sentences, so the voice can start on the first one.

    Latin punctuation needs a space after it, which keeps "2.5" and "7:30." intact.
    """
    buf = ""
    async for piece in pieces:
        buf += piece
        while m := _END.search(buf):
            head, buf = buf[:m.end()].strip(), buf[m.end():]
            if head:
                yield head
    if buf.strip():
        yield buf.strip()
