| Engine | Lang | Clips | Clean error (95% CI) | Clean CER | Babble error (95% CI) | Words invented on no speech |
|---|---|---|---|---|---|---|
| cohere | vi | 40 | 3.5% [1.9, 5.3] | 2.2% | 3.9% [2.2, 5.7] | 0/4 |
| cohere | en | 40 | 2.0% [1.1, 2.8] | 1.1% | 2.2% [1.2, 3.3] | 0/4 |
| cohere | ja | 40 | 1.6% [1.0, 2.4] | 1.6% | 1.5% [0.9, 2.2] | 0/4 |
| tinyasr | vi | 40 | 5.5% [3.6, 7.5] | 3.3% | 6.0% [4.1, 8.1] | 0/4 |
| tinyasr | en | 40 | 7.5% [5.2, 10.0] | 3.1% | 14.5% [9.3, 21.3] | 0/4 |
| tinyasr | ja | 40 | 6.7% [4.9, 8.9] | 6.7% | 9.7% [7.3, 12.4] | 0/4 |
| whisper-large-v3 | vi | 40 | 8.2% [6.0, 10.7] | 4.2% | not run | 4/4 |
| whisper-large-v3 | en | 40 | 2.9% [1.7, 4.1] | 1.4% | not run | 4/4 |
| whisper-large-v3 | ja | 40 | 3.9% [2.8, 5.0] | 3.9% | not run | 4/4 |
| whisper-turbo | vi | 40 | 9.2% [6.8, 11.5] | 4.7% | 10.5% [7.8, 13.3] | 4/4 |
| whisper-turbo | en | 40 | 3.0% [1.8, 4.3] | 1.6% | 5.1% [3.2, 7.0] | 4/4 |
| whisper-turbo | ja | 40 | 3.4% [2.4, 4.5] | 3.4% | 6.1% [5.0, 7.3] | 4/4 |

Error counts words for EN, syllables for VI and characters for JA.

| Engine | Device | Seconds of work per second of audio |
|---|---|---|
| cohere | cpu | 0.26 |
| tinyasr | cpu | 0.03 |
| whisper-large-v3 | cpu | 1.03 |
| whisper-turbo | cpu | 0.37 |

**Failures**

None.
