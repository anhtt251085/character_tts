# S0 findings, 2026-12-22

**No model has been ranked, and nothing here is a quality result.** S0 is partly
done: artifacts are pinned and hashed, the adapters exist, and they were smoke
tested on a 4-core CPU with synthetic voices. Three things block the rest.

## Blockers

| Needed | Why | Blocks |
|---|---|---|
| A host with an RTX 4090 24 GB | This session had no GPU. Latency, VRAM and training checks need one. | Rest of S0, S1 onward |
| P-DEV recordings: 2 consenting adults per language, 30 min each | The spec forbids public voices, and synthetic ones say nothing about identity. | S1 |
| Decisions on language scope, gates, weights and rights | The spec requires approval before the benchmark is locked. | S3, S4 |

## Admission status

Weight licenses are as stated on each model card. Data provenance, counsel review
and owner sign-off are "not validated" for every model in
[candidate_registry.yaml](../reports/candidate_registry.yaml).

| Model | Weights | Listed languages | CPU smoke run | Training check |
|---|---|---|---|---|
| VCP2 | Apache 2.0 | VI, EN, JA | @VCP2@ | Not run, needs GPU |
| VNT3 | Apache 2.0 | VI, EN | 20/20 cases, streaming works | Not run; script refuses to start without CUDA |
| MOSS4 | Apache 2.0 | VI, EN, JA | @MOSS4@ | Not run, and likely blocked on 24 GB (below) |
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
   and "one một phần hai hours" for "1½ hours". Run the normalized-text track to
   separate this from the voice model.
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
   needs native listeners.
9. **CH05 is retired.** Its README says it is unmaintained since August 2026, so I
   suggest dropping it.
10. **VieNeu v4 is not a candidate.** It is newer, but proprietary and API-only,
    which fails the self-hosting requirement.

## Smoke results

These numbers show only that each pipeline produces speech that an ASR can read.
Do not compare models with them:

- Each language has one synthetic voice, made by VCP2 itself.
- The CPU was shared between jobs, so RTF and TTFA say nothing about a GPU.
- The ASR was `whisper-large-v3-turbo`, not the pinned `large-v3`, and it has not
  been checked against human recordings.
- VCP2 and MOSS4 ran a subset, because they are slow on a CPU.

@TABLE@

## Next steps

1. Run the S0 commands in the [README](../README.md) on the 4090.
2. Run each official training script for a few steps there, then save, reload and
   synthesize. This closes the last S0 check.
3. Have native linguists correct `bench/manifests/dev_prompts.jsonl`. All 36 prompts
   are drafts.
4. Record the P-DEV speakers and run S1.

Not built yet: adaptation subsets and training wrappers (S2), locked tests, the
load test at 1/4/8/16 streams, safety tests (E6) and the scorecard (S3, S4).
