# Recording guide: test speakers (P-DEV, draft)

Record two adults per language, two sessions each, on different days. Aim for 15
accepted minutes per session. Allow an hour, including breaks.

## Before the session

- Signed consent, with boxes 1 to 4 ticked. No form, no recording.
- Give the speaker a code such as `P_DEV_VI_01`, and a grant number. Use only these in
  file names.
- Ask how the speaker describes their own accent (for example "Huế, living in Hà Nội")
  and write it down in their words. Never ask them to imitate another accent.
- Quiet, soft-furnished room. Turn off fans and air conditioning; silence phones.
- Settings: **48 kHz, 24-bit, mono WAV**, with no noise reduction, compression or automatic gain.
- Microphone about 20 cm away and slightly to the side, in the same position both days.
  Set the level so loud speech peaks near -12 dB and never reaches 0.
- Record 10 seconds of silence first. Listen back on headphones before continuing.

## Session plan

Use the scripts in [scripts.md](scripts.md).

| Part | Session 1 | Session 2 | Accepted time, each |
|---|---|---|---|
| Reading passages | Passages 1 and 2 | Passages 3 and 4 | 1 min |
| Test prompts | All 12 | The same 12 | 1 min |
| Conversation lines | Lines 1 to 20 | Lines 21 to 40 | 2 min |
| Free talk | Topics 1 to 6 | Topics 7 to 12 | 11 min |

Free talk gives natural speech without a very long script. Two things need care:
- Names of other people, addresses and similar details must not come up. Cut them if they do.
- The speaker's own words need a transcript. A native speaker must check it.

If TLA wants scripted material only, about 250 more lines per language are needed.

**Passages.** Read both of the session's passages back to back, in one take of at least
35 seconds. One passage alone is too short. If the speaker stumbles, start the pair
again; do not join takes. The 3, 10 and 30 second reference
clips are all cut from one take.

**Noisy copy, session 1.** Read passage 2 again into a phone at arm's length, with
ordinary background sound such as a café or street. Do not play music.

**Test prompts.** The 12 lines for the language are in `bench/manifests/dev_prompts.jsonl`.
The last four are one sentence in four deliveries: neutral, cheerful, calm and serious.
Let the speaker find their own version. Do not act it out for them.

## Accept or redo

Redo a line when it has a wrong or missing word, clipping, a bump, a second voice or
background noise. Keep ordinary breaths and small pauses. Do not "correct" the
speaker's natural accent; note it. Stop if the speaker's voice is tired.

## After the session

1. Keep the original files unchanged. Cut copies.
2. Name files `<speaker>_<session>_<part>_<number>.wav`, for example
   `P_DEV_VI_01_s01_passages_1.wav`.
3. Cut four references from session 1: clean 3, 10 and 30 seconds starting at the same
   point in the passage take, and 10 seconds from the noisy copy. Cut between words.
4. Write the exact words of each clip into `private/references.jsonl`. The format is in
   the [README](../../README.md).
5. Compare generated speech with the prompts from **session 2**, so a reference and its
   comparison never come from the same day.
6. Store audio only in the approved location. **Never commit it to Git**, email it or
   put it in a chat.

## If a speaker withdraws

Look up the grant number. Delete the original and cut recordings, reference records,
generated clips in every run and listening pack, and backups. Write down the date and
who did it, and confirm to the speaker by the deadline in the form.
