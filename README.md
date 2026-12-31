# TLA character voice

Three parts: the [TTS model evaluation](#run-s0-on-the-gpu-host) (on hold), a
[speech-input comparison](#speech-input-asr), and a
[live conversation loop](#talk-to-the-character-live-loop).

## TTS evaluation

Harness for the TLA TTS Base Model Evaluation Spec v0.1. It covers stages S0
(admission) and S1 (native dev benchmark). S2 to S4 are not built yet; the spec
gates them on S0/S1 results.

Read [docs/s0_findings.md](docs/s0_findings.md) first: it lists what was checked,
what blocks the evaluation, and spec changes that need a decision.

| ID | Checkpoint | Role | Adapter |
|---|---|---|---|
| VCP2 | openbmb/VoxCPM2 | mandatory | yes |
| VNT3 | pnnbao-ump/VieNeu-TTS-v3-Turbo | mandatory (VI/EN) | yes |
| MOSS4 | OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 | mandatory | yes |
| QW06, QW17 | Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-Base | EN/JA comparator | yes |
| MN100 | OpenMOSS-Team/MOSS-TTS-Nano-100M | optional | yes |
| MOSS8, CH05 | MOSS-TTS-v1.5, chatterbox | optional | registered only |

## Run S0 on the GPU host

Needs an RTX 4090, `uv`, `git`, `ffmpeg` and about 60 GB of disk. Everything
lands in `.work/` and `private/`, both ignored by Git.

```bash
uv run --no-project --with huggingface_hub --with pyyaml python -m bench.registry fetch VCP2 VNT3 MOSS4 QW06
```

```bash
bash bench/setup_envs.sh cu128 vcp2 vnt3 moss qwen score
```

```bash
.work/envs/score/bin/python -m bench.registry report
```

Make synthetic references, which clone no real person, and build the 30 E0 cases:

```bash
.work/envs/vcp2/bin/python -m bench.smoke_references --out private/smoke
```

```bash
.work/envs/score/bin/python -m bench.cases E0 --references private/smoke/references.jsonl --out private/cases_e0.jsonl
```

Run each model in its own environment, with no other GPU job running:

```bash
for m in VCP2:vcp2 VNT3:vnt3 MOSS4:moss QW06:qwen; do
  .work/envs/${m#*:}/bin/python -m bench.run ${m%:*} --cases private/cases_e0.jsonl --out private/runs/E0_${m%:*}
done
```

Time to first audio needs native streaming (QW06 has none in its package):

```bash
for m in VCP2:vcp2 VNT3:vnt3 MOSS4:moss; do
  .work/envs/${m#*:}/bin/python -m bench.run ${m%:*} --stream --cases private/cases_e0.jsonl --out private/runs/E0_${m%:*}_stream
done
```

```bash
.work/envs/score/bin/python -m bench.score --cases private/cases_e0.jsonl private/runs/E0_*
```

Scoring transcribes every clip with Whisper large-v3 and Cohere Transcribe 2 (a 4.3 GB
download on first use). The report shows both error rates and never averages them.
Listen to clips where they disagree.

```bash
.work/envs/score/bin/python -m bench.report private/runs/E0_* --out reports/e0_gpu.md
```

## Run S1 with consented speakers

Record two P-DEV adults per language. Describe each reference clip in
`private/references.jsonl`, one JSON object per line:

```json
{"reference_group": "vi01_10s", "speaker_id": "P_DEV_VI_01", "lang": "vi", "seconds": 10, "condition": "clean", "path": "audio/vi01_10s.wav", "text": "exact transcript", "session_id": "s01", "rights_id": "grant-01", "split": "dev"}
```

Each speaker needs clean 3, 10 and 30 second clips and a noisy 10 second clip.
Records without a `rights_id`, or not in the dev split, are refused.
Build the cases with `bench.cases E1`, then run, score and report as above.
Add `--audio-only` for the track that withholds reference transcripts, and
`--spoken-text` for the track that sends normalized text to every model.

Then collect blind ratings from native listeners:

```bash
.work/envs/score/bin/python -m bench.listen build private/runs/E1_VCP2 private/runs/E1_VNT3 private/runs/E1_MOSS4 --cases private/cases_e1.jsonl --out private/listen/vi --lang vi
```

Send raters the `private/listen/vi` folder only. The `vi.key.json` file beside
it reveals the models. Join the CSVs they return with `bench.listen summarise`.

## Speech input (ASR)

Compares recognisers on real human speech from the public FLEURS test set (CC BY 4.0),
clean and with other people talking, plus clips with no speech at all. Results:
[reports/asr.md](reports/asr.md).

```bash
bash bench/setup_envs.sh cu128 live
```

Download `test.tsv` and `audio/test.tar.gz` for `vi_vn`, `en_us` and `ja_jp` from
[google/fleurs](https://huggingface.co/datasets/google/fleurs) into `.work/fleurs/<locale>/`
and unpack the archives there. Then:

```bash
.work/envs/live/bin/python -m asr.bench data --fleurs .work/fleurs --out private/asr/clips.jsonl
```

```bash
.work/envs/live/bin/python -m asr.bench run whisper-turbo whisper-large-v3 cohere --clips private/asr/clips.jsonl --out private/asr/runs
```

```bash
.work/envs/live/bin/python -m asr.bench report private/asr/runs --out reports/asr.md
```

TinyASR is optional: run `bash asr/setup_tinyasr.sh` (needs `cargo`), then add `tinyasr`
to the list. It is GPL-3.0, so keep it to internal tests until counsel clears it.

## Talk to the character (live loop)

A browser page where you speak and the character answers. It handles turn-taking and
interruptions. Claude writes the replies, in the character described in
[live/persona.md](live/persona.md) (a draft). The default voice
(`espeak-ng`) is a robotic placeholder; VoxCPM2 can replace it, as shown below.

```bash
sudo apt-get install -y espeak-ng
```

```bash
.work/envs/live/bin/python -m live.server --asr cohere --device cuda
```

The replies need a Claude API key. Set it in the shell that starts the server, never in
a file in this repository:

```bash
read -rs TLA_ANTHROPIC_API_KEY && export TLA_ANTHROPIC_API_KEY
```

For a natural voice, install VoxCPM2 (needs a GPU to keep up), then invent a voice for the
character. It copies no real person. Listen to `private/voice/mai.wav` and change `--seed`
or `--voice` until it fits:

```bash
.work/envs/live/bin/python -m bench.registry fetch VCP2
```

```bash
bash bench/setup_envs.sh cu128 vcp2
```

```bash
.work/envs/vcp2/bin/python -m live.make_voice --seed 7
```

```bash
.work/envs/live/bin/python -m live.server --asr cohere --device cuda --voice VCP2
```

`python -m live.voice_samples` makes sample recordings and prints how fast the voice is.

A voice copies the accent of its recording, so a language can have its own. This asks for a
southern Vietnamese one, in `private/voice/mai.vi.wav` (the speaker may then differ by language):

```bash
.work/envs/vcp2/bin/python -m live.make_voice --lang vi --seed 7 --out private/voice/mai.vi.wav --voice "An elegant young woman from Saigon, soft Southern Vietnamese accent, graceful, gentle and unhurried"
```

VCP2 is used here to try the app; the voice model has not been chosen.

To run without a key, add `--brain scripted`: the character then only repeats what it hears.
What the user says is sent to Anthropic as text. Audio stays on the host.

Open http://localhost:8765 in Chrome. For a remote host, forward the port first with
`ssh -L 8765:localhost:8765 HOST`, because browsers allow the microphone only on
localhost or HTTPS. There is no login, so do not expose the port to a network.

| To change | Edit |
|---|---|
| The voice | `live/voice.py`: a class with `sample_rate` and `speak(text, lang)` |
| The character's personality | `live/persona.md` |
| How numbers are read aloud | `live/spoken.py` |
| The LLM | `--model`, or a class with `reply(history, lang)` like the one in `live/claude_brain.py` |
| How long it waits, how easily it is interrupted | `TurnConfig` in `live/turns.py` |

Delays and token counts go to `private/live/turns.jsonl`. Turn delays are in milliseconds
after the user stops talking. Audio and words are not saved.

To judge the character without speaking, run 30 test conversations in three languages and
read the result. This makes about 30 paid API calls:

```bash
.work/envs/live/bin/python -m live.brain_check
```

## Recording and review

Draft consent form, recording guide, scripts and reviewer guide:
[docs/recording](docs/recording/README.md).

## TTS benchmark rules the code enforces

- Every scheduled case gives one row, failures included, from one attempt. Library
  retries are turned off in `bench/configs/settings.yaml`.
- Adapters never see critical units, accepted variants or target audio, and see
  the spoken form only in the `--spoken-text` track.
- Models load from pinned local folders with the Hugging Face Hub offline.
- With one speaker, reports give no confidence interval.
- Reports never rank models. ASR error and speaker cosine are diagnostics.

Tests: `.work/envs/live/bin/python -m pytest -q`
