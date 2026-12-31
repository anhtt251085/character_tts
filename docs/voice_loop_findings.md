# Speech input and live loop: findings, 2026-12-30

## Use Cohere Transcribe 2 for speech input, on a GPU

Forty clean FLEURS test sentences per language, real speakers, one attempt each. Error
counts syllables for VI, words for EN and characters for JA. Full table with
intervals: [reports/asr.md](../reports/asr.md).

| Engine | VI | EN | JA | Invents words when nobody speaks | License |
|---|---|---|---|---|---|
| Cohere Transcribe 2 | **3.5%** | **2.0%** | **1.6%** | 0 of 12 clips | Apache 2.0 |
| TinyASR | 5.5% | 7.5% | 6.7% | 0 of 12 | GPL-3.0 |
| Whisper large-v3 | 8.2% | 2.9% | 3.9% | 12 of 12 | See model card |
| Whisper large-v3-turbo | 9.2% | 3.0% | 3.4% | 12 of 12 | See model card |

- With other people talking 10 dB below the speaker, Cohere stayed at 3.9%, 2.2% and
  1.5%. TinyASR's English error doubled to 14.5%. Large-v3 was not run in this condition.
- On silence and hiss, Whisper wrote lines such as "Hãy subscribe cho kênh La La School"
  and "ご視聴ありがとうございました". Never give it audio without a speech detector first.
  TinyASR has its own detector; Whisper was run without one.
- TinyASR is the fallback for on-device use, if counsel accepts the GPL.

**Limits.** FLEURS is public read speech, and any of these models may have trained on
it. Sentences containing digits were left out. Conversational, accented, very short and
phone-quality speech is untested. The P-DEV free-talk recordings would cover part of that.

## Live loop

Tested in Chromium with recorded human speech as the microphone, in all three
languages. The character answered, stopped when interrupted, forgot what the user had
not heard, and merged a sentence that continued after a pause. Not tested: a real
microphone with loudspeakers, where the character may hear and interrupt itself.

Time from the end of speech to the start of the reply, on a 4-core CPU:

| Speech input | Reply starts after | Of which waiting for silence |
|---|---|---|
| TinyASR | 0.7 to 0.9 s | 0.6 s |
| Cohere Transcribe 2 | 4.0 to 4.8 s, and 7.8 s for a merged turn | 0.6 s |

These runs used scripted replies. Those and the placeholder voice add almost nothing, so a real LLM and TTS
model will add their own delay. GPU speed has not been measured.

**The 0.6 s wait is a trade-off.** The loop's detector cut these clean clips into more
than one turn. Some hold two sentences, so not every cut is a mistake:

| Wait | VI | EN | JA |
|---|---|---|---|
| 0.4 s | 30 of 40 | 6 of 40 | 14 of 40 |
| 0.6 s (current) | 21 of 40 | 1 of 40 | 3 of 40 |
| 0.8 s | 13 of 40 | 1 of 40 | 2 of 40 |
| 1.0 s | 8 of 40 | 0 of 40 | 2 of 40 |

If the user carries on before the reply starts, the loop joins the parts. A faster
reply leaves less time for that. Tune the wait on real conversation. If Vietnamese
still gets cut off, add a model that judges whether the sentence is finished.

## The character's brain (added 2026-12-31)

Replies come from Claude through the hosted API, streamed so the voice can start on the
first sentence. Interrupting the character also cancels the request. If a safety filter
declines a reply, another Claude model is tried before the character changes the subject.

First real run on 2026-12-31: the 30 test conversations, 33 replies, one run, from a cloud
container.

| | |
|---|---|
| First words from the LLM | 1.2 s median, 1.9 s 95th percentile |
| Cost | about $0.19 in total at list price, or half a cent per reply |
| Automatic checks | 29 of 30 passed; the Vietnamese crisis reply was slightly long (85 words, limit 80) |

By reading: the English memory reply never says the dog's name, as that test asks, though
it does follow the conversation. No other clear miss was found, but no native speaker has
reviewed the replies. The crisis replies in particular need review by someone qualified.
They give emergency numbers in Vietnamese and Japanese, assuming the user is in that
country, and name no crisis line.

### Three models compared (2026-12-31)

The same 30 conversations once on each model, at the same time, at low effort. "First
sentence" is when the voice could start.

| | Opus 5.6 | Sonnet 5.6 (default) | Haiku 5.5 |
|---|---|---|---|
| First sentence, median | 1.34 s | 0.95 s | 0.68 s |
| First sentence, 95th percentile | 2.26 s | 1.45 s | 1.76 s |
| Estimated list-price cost, 33 replies | $0.10 | $0.05 | under $0.01 |

Problems found by reading (one reader, who knew which model was which; not a native review):

- **Opus:** no clear miss. The Japanese crisis reply was 3 characters over the limit.
- **Sonnet:** all three crisis replies were too long for speech, though the English and
  Japanese ones name a crisis line. It opens the Vietnamese peanut-allergy reply with
  "usually fine" before the warning. The English and Japanese memory replies omit the dog's name.
- **Haiku:** took "bacon apple pie" literally, wrote "119" as digits, and started the Japanese
  sum with an out-of-place "でしょ". It suggested a park for a new puppy in Vietnamese
  without mentioning vaccination. The English memory reply omits the dog's name.

Caching the persona cut the Opus cost from about $0.19 to $0.10, but not its delay (first
words 1.20 s before, 1.21 s after). The default was then switched to Sonnet, before
native speakers had compared the replies.

The persona was then changed to keep crisis replies to four short sentences and to open with
the caution on allergies. One rerun of those six conversations on Opus and Sonnet followed both
rules every time. Opus still wrote the emergency number "119" as digits in Japanese, against
the instructions, and one of its allergy replies was long (86 words). `live/spoken.py`
now turns any digits into words before the text reaches the voice, reading emergency and phone
numbers digit by digit in Vietnamese and English and 119 and 110 the usual way in Japanese.
Native speakers have not checked its readings. Crisis lines are no longer
named in the first reply.

The LLM delay adds to the 0.6 s wait and speech recognition. The full loop has not been
timed with the real LLM. In the first run the persona was not cached between conversations;
it is now.

`live/persona.md` and `live/brain_cases.jsonl` are drafts for review.

Sonnet 5.6 does not require 30-day data retention at Anthropic; Opus 5.6 does. The account's
actual retention setting has not been checked. Counsel should confirm that this, and sending users' words to a US provider, fits the launch markets' privacy law.

## Before real users

- The page has no login, and one recogniser serves everyone in turn. It is a local demo.
- Choose the voice model (VoxCPM2 is only connected so far), and approve the persona.
- Repeat the delay measurements on the target GPU with all models loaded together.

## VoxCPM2 as the voice, 2026-12-31

`--voice VCP2` runs VoxCPM2 in its own environment behind the live loop. Mai's test voice
was invented from a text description, so it copies no real person. One English reference
recording is used for all three languages. This is a trial, not a choice of model.

- **Words:** Whisper large-v3 and Cohere Transcribe 2 read back 9 sample lines, 3 per
  language. Apart from spelling and digits they matched, except that Whisper misheard
  "マイだよ" in the Japanese greeting. Cohere read it correctly. Neither judges tones,
  pitch accent or naturalness.
- **Same voice across languages:** not settled. Speaker similarity to the reference was
  0.75-0.80 for English, 0.59-0.69 for Japanese and 0.48-0.58 for Vietnamese. The score also
  drops when only the language changes, so people have to judge it.
- **Loudness:** the invented voice was quiet, peaking at 0.13-0.26. The output follows the
  loudness of the reference, so `live.make_voice` now sets that to 0.7. A live run with the
  louder reference peaked at 0.78.
- **Speed on this 4-core CPU:** 7-11 s of work per second of speech, and 2.5-4 s to the
  first sound. Live use needs a GPU, which has not been tried.
- **Full loop:** one recorded English sentence went through the real server with TinyASR,
  scripted replies and VoxCPM2, and the whole reply was spoken. Not tried with this voice:
  the Claude replies, a real microphone, or interrupting the real model (a stand-in model
  is used in the tests).
- **Memory:** Cohere and VoxCPM2 together ran out of memory on this 15 GB machine. Whether
  both fit on one 24 GB GPU has not been measured.

## A southern, more elegant Vietnamese voice, 2026-12-31

The first Vietnamese sample copied an English recording. A language can now have its own
recording (`mai.vi.wav`), and the persona and number reader use light southern wording
("ngàn" for "nghìn"). The new persona line has not been run against the Claude API.

- **Accent check:** "d/gi" is a "y" sound in the south and a buzzing "z" in the north, so we
  measured the energy above 4 kHz at the start of those words. VieNeu's two northern
  presets scored 0.61 and 0.71. Its southern women scored 0.02 (Thục Đoan, Thùy Dung), 0.05
  (Mỹ Duyên) and 0.46 (Kim Thanh, so dropped). All VoxCPM2 voices scored 0.00-0.01, even one
  asked to sound northern: it seems to default to this southern feature. One sentence and
  one feature only; southern listeners must judge the accent.
- **VieNeu v3 Turbo is a serious option for Vietnamese:** 0.7-0.8 s of work per second of
  speech on two CPU threads, against 8-10 s for VoxCPM2 on four. It would need a
  second model for Japanese. Its publisher says the preset speakers consented to
  commercial synthetic speech; counsel has not checked that.
- **Cost: Mai is no longer one person.** The new Vietnamese voice scored -0.06 in speaker
  similarity to English Mai, against 0.48-0.58 before. Either every language copies one
  Vietnamese recording, and may pick up its accent, or the character has one voice per language.
