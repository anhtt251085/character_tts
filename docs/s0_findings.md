# S0 findings, 2026-12-22

**No model has been ranked, and nothing here is a quality result.** S0 is partly
done: artifacts are pinned and hashed, the adapters exist, and they were smoke
tested on a 4-core CPU with synthetic voices. Three things block the rest.

## Blockers

| Needed | Why | Blocks |
|---|---|---|
| A host with an RTX 4090 24 GB | This session had no GPU. Latency, VRAM and training checks need one. | Rest of S0, S1 onward |
| P-DEV recordings: 2 consenting adults per language, 30 min each | The spec forbids public voices, and synthetic ones say nothing about identity. | S1 |
| Decisions on gates, weights and rights | The spec requires approval before the benchmark is locked. | S3, S4 |

## Language scope

Japanese is required at launch (project decision, 2026-12-26). This section assumes
Vietnamese and English are required too, as in the spec. Under gate L1, a model
that does not officially support all three cannot be the single backbone.

| Model | Role now |
|---|---|
| VCP2, MOSS4 | The two candidates for the single backbone |
| MOSS8 | Also lists all three, but is optional, larger (17 GB of weights) and has no adapter yet |
| VNT3 | VI/EN comparator only |
| QW06, QW17, MN100, CH05 | EN/JA comparators only |

What follows from this:

- If MOSS4 cannot be fine-tuned (finding 1), VCP2 is the only mandatory candidate
  left. Decide early whether to pay for a larger GPU for MOSS4 training.
- S2 needs one EN and one JA actor, 3 hours each, as well as the VI actors. Without
  them the spec marks the unified adaptation score incomplete.
- If neither candidate passes, the spec allows a language-routed setup such as VNT3
  for VI and QW06 for EN/JA, but only with explicit approval.

## Admission status

Weight licenses are as stated on each model card. Data provenance, counsel review
and owner sign-off are "not validated" for every model in
[candidate_registry.yaml](../reports/candidate_registry.yaml).

| Model | Weights | Listed languages | CPU smoke run | Training check |
|---|---|---|---|---|
| VCP2 | Apache 2.0 | VI, EN, JA | 6/6 cases, streaming works | Not run, needs GPU |
| VNT3 | Apache 2.0 | VI, EN | 20/20 cases, streaming works | Not run; script refuses to start without CUDA |
| MOSS4 | Apache 2.0 | VI, EN, JA | 4/4 cases, streaming works | Not run, and likely blocked on 24 GB (below) |
| QW06 | Apache 2.0 | EN, JA | 20/20 cases, no streaming in package | Not run, needs GPU |
| MN100 | Apache 2.0 | EN, JA | 20/20 cases, streaming works | Not run, needs GPU |

QW17 uses the QW06 adapter but was not run. MOSS8 and CH05 are registered only;
their weights were not downloaded or hashed.

## Findings that change the plan

1. **MOSS4 fine-tuning probably does not fit one 24 GB card.** The checkpoint holds
   4.55B parameters in bf16. The official SFT script passes all of them to AdamW in
   that dtype, so weights, gradients and two optimizer states need about 36 GB
   before activations. Expect "resource-blocked" unless a larger card or ZeRO
   offload is approved. This is arithmetic, not a measurement.
2. **MOSS4 serving is tight on 24 GB.** Weights take 9.1 GB and the codec's default
   fp32 weights 8.5 GB, about 17.6 GB before caches. Running 4 streams with 1 GB of
   headroom must be measured early. A bf16 codec saves about 4 GB and is documented
   for inference.
3. **VNT3's English text front end misreads common formats.** Its normalizer,
   called directly, returns "march three rd" for "March 3rd", "p dot m" for "p.m.",
   and "one một phần hai hours" for "1½ hours". Run the `--spoken-text`
   track to separate this from the voice model.
4. **VNT3 ignores reference audio after 8 seconds.** The spec's 10 and 30 second
   conditions therefore collapse into one for this model.
5. **Three candidates have no style control when cloning.** VNT3 documents its
   `style` argument as ignored, and QW06 Base and MN100 document none. The scorecard
   gives them 0 of 10 points for style by rule.
6. **Two libraries retry silently by default.** VoxCPM2 regenerates bad cases up to
   3 times, and VNT3 regenerates very short chunks. Both are turned off here, since
   the spec scores the first result.
7. **The VNT3 repo holds two different models.** The SDK loads `update/`, not the
   `model.safetensors` at the repo root. The registry pins `update/`.
8. **ASR cannot judge Vietnamese tones.** On "Ma, má, mà, mả, mã, mạ" the ASR wrote
   "má" for most syllables. That could be the ASR or the voice, so the tone gate
   needs native listeners. Cohere Transcribe 2 had the same trouble on that line.
9. **CH05 is retired.** Its README says it is unmaintained since August 2026, so I
   suggest dropping it.
10. **MOSS4 prints a tokenizer warning.** With upstream's pinned `transformers` 5.0.0
    it says the tokenizer regex may be wrong. Ask upstream before S1.
11. **MN100's adapter is not yet at product parity.** It skips the WeText and robust
    text cleanup that upstream's `infer.py` enables by default. Its Japanese smoke
    output misread kanji and numbers, which may come from this. Add the cleanup
    before using MN100 in S1.
12. **VieNeu v4 is not a candidate.** It is newer, but proprietary and API-only,
    which fails the self-hosting requirement.

## Smoke results

These numbers show only that each pipeline produces speech that an ASR can read.
Do not compare models with them:

- Each language has one synthetic voice, made by VCP2 itself.
- The CPU was shared between jobs, so RTF and TTFA say nothing about a GPU.
- Whisper was `large-v3-turbo`, not the pinned `large-v3`, and has not been checked
  against human recordings. Cohere Transcribe 2, added 2026-12-29, is the pinned
  version. Our wrapper gave its published transcripts on 6 of 6 real FLEURS clips.
- Prompt variants now accept digits and words mixed ("572 lúc bảy giờ ba mươi"),
  because the recognisers do that. The error rates below use the new variants. Added
  variants only mix readings that were already listed, and still need linguist review.
- VCP2 and MOSS4 ran a subset, because they are slow on a CPU. Streaming was
  checked on 1 case each for VCP2 and MOSS4, and 4 each for VNT3 and MN100.

| Model | Lang | Completed | Whisper error | Cohere error | Reference cosine |
|---|---|---|---|---|---|
| VCP2 | VI | 3/3 | 0.037 | 0.000 | 0.80 |
| VCP2 | EN | 2/2 | 0.000 | 0.000 | 0.66 |
| VCP2 | JA | 1/1 | 0.000 | 0.000 | 0.82 |
| VNT3 | VI | 10/10 | 0.055 | 0.050 | 0.71 |
| VNT3 | EN | 10/10 | 0.035 | 0.025 | 0.51 |
| MOSS4 | VI | 2/2 | 0.196 | 0.134 | 0.69 |
| MOSS4 | EN | 1/1 | 0.000 | 0.000 | 0.64 |
| MOSS4 | JA | 1/1 | 0.167 | 0.000 | 0.79 |
| QW06 | EN | 10/10 | 0.088 | 0.096 | 0.70 |
| QW06 | JA | 10/10 | 0.037 | 0.026 | 0.83 |
| MN100 | EN | 10/10 | 0.027 | 0.057 | 0.55 |
| MN100 | JA | 10/10 | 0.422 | 0.251 | 0.77 |

ASR error counts syllables for VI, words for EN and characters for JA.

## Next steps

1. Run the S0 commands in the [README](../README.md) on the 4090.
2. Run each official training script for a few steps there, then save, reload and
   synthesize. This closes the last S0 check.
3. Have native linguists correct `bench/manifests/dev_prompts.jsonl`. All 36 prompts
   are drafts.
4. Record the P-DEV speakers and run S1.

Not built yet: adaptation subsets and training wrappers (S2), locked tests, the
load test at 1/4/8/16 streams, safety tests (E6) and the scorecard (S3, S4).
