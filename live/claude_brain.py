"""The character's mind, on the Claude API.

The key comes from TLA_ANTHROPIC_API_KEY. Without it the SDK looks for its usual
credentials (ANTHROPIC_API_KEY, or a sign-in from `ant auth login`).

What the user said and the persona are sent to Anthropic. Audio is not.
"""
import os
import time
from pathlib import Path

import anthropic

from .brain import BrainError

MODEL = "claude-sonnet-5-6"
PERSONA = Path(__file__).with_name("persona.md")
LANGUAGE = {"vi": "Vietnamese", "en": "English", "ja": "Japanese"}
DECLINED = {"vi": "Chuyện này mình không nói được. Mình nói chuyện khác nhé?",
            "en": "I can't talk about that one. Shall we talk about something else?",
            "ja": "ごめん、その話はできないんだ。ほかの話をしない？"}


def to_messages(history):
    """User turns can follow each other when a reply was never heard; join them."""
    out = []
    for h in history:
        if out and out[-1]["role"] == h["role"]:
            out[-1]["content"] += "\n" + h["text"]
        else:
            out.append({"role": h["role"], "content": h["text"]})
    return out


class ClaudeBrain:
    def __init__(self, model=MODEL, persona=PERSONA, client=None, log=lambda row: None):
        key = os.environ.get("TLA_ANTHROPIC_API_KEY")
        # A late answer is useless in conversation, so give up sooner than the SDK's ten minutes.
        options = {"timeout": 20.0, "max_retries": 1} | ({"api_key": key} if key else {})
        self.client = client or anthropic.AsyncAnthropic(**options)
        self.model, self.log = model, log
        self.persona = Path(persona).read_text(encoding="utf-8").strip()

    async def reply(self, history, lang):
        start, first, final = time.monotonic(), None, None
        # If a safety filter misfires, another Claude model answers. Haiku has no such fallback.
        fallback = {} if "haiku" in self.model else {
            "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        try:
            async with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=4000,  # covers hidden thinking too; the persona keeps speech short
                output_config={"effort": "low"},  # least thinking, so the first words come sooner
                system=[{
                    "type": "text",
                    "text": f"{self.persona}\n\nSpeak {LANGUAGE[lang]}, unless the user asks for another language.",
                    "cache_control": {"type": "ephemeral"},  # shared by every conversation in this language
                }],
                messages=to_messages(history),
                cache_control={"type": "ephemeral"},  # this conversation so far
                **fallback,
            ) as stream:
                async for text in stream.text_stream:
                    if first is None:
                        first = round(1000 * (time.monotonic() - start))
                    yield text
                final = await stream.get_final_message()
            if final.stop_reason == "refusal":
                yield " " + DECLINED[lang]
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise BrainError("The LLM key was rejected. Check TLA_ANTHROPIC_API_KEY.") from e
        except anthropic.NotFoundError as e:
            raise BrainError(f"This key cannot use the model {self.model}.") from e
        except anthropic.RateLimitError as e:
            raise BrainError("The LLM is over its rate limit. Try again in a moment.") from e
        except anthropic.APIStatusError as e:
            raise BrainError(f"The LLM returned an error ({e.status_code}).") from e
        except anthropic.APIConnectionError as e:
            raise BrainError("The LLM could not be reached.") from e
        except TypeError as e:  # how the SDK reports that it found no credentials
            if "authentication" not in str(e):
                raise
            raise BrainError("No LLM key found. Set TLA_ANTHROPIC_API_KEY and restart.") from e
        finally:
            row = {"kind": "llm", "first_text_ms": first, "total_ms": round(1000 * (time.monotonic() - start))}
            if final:
                u = final.usage
                row |= {"model": final.model, "stop": final.stop_reason, "in": u.input_tokens,
                        "cache_read": u.cache_read_input_tokens, "cache_write": u.cache_creation_input_tokens,
                        "out": u.output_tokens}
            self.log(row)
