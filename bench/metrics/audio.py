"""Signal checks behind the stability metric. Thresholds are dev-calibration drafts."""
import numpy as np


def audio_checks(x, sr, top_db=45):
    mono = x.mean(axis=1) if x.ndim == 2 else x
    hop = max(1, int(sr * 0.02))
    n = len(mono) // hop
    if n == 0:
        return {"lead_silence_s": None, "longest_silence_s": None, "clipped_fraction": None}
    rms = np.sqrt((mono[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
    voiced = np.flatnonzero(rms > rms.max() * 10 ** (-top_db / 20))
    gaps = np.diff(voiced) - 1
    lead, tail = voiced[0], n - 1 - voiced[-1]
    return {
        "lead_silence_s": round(lead * 0.02, 2),
        "longest_silence_s": round(max(gaps.max(initial=0), tail) * 0.02, 2),
        "clipped_fraction": round(float((np.abs(x) >= 0.999).mean()), 6),
    }
