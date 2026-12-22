"""Common adapter interface (spec section 4).

An adapter only ever sees the text, locale, style label and reference. It never
sees the target recording, spoken form or critical units.
"""
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np

LANGUAGE = {"vi": "Vietnamese", "en": "English", "ja": "Japanese"}


@dataclass(frozen=True)
class Reference:
    path: str
    text: Optional[str] = None


@dataclass(frozen=True)
class Request:
    text: str
    lang: str  # "vi" | "en" | "ja"
    style: str = "neutral"
    seed: int = 0
    # The canonical transcript is passed only when the run allows it; adapters
    # that cannot use one ignore it and say so in `uses_ref_text`.
    use_ref_text: bool = True


class Unsupported(Exception):
    """The model has no documented way to serve this request."""


class Adapter:
    streaming = False
    uses_ref_text = False
    seedable = True

    def __init__(self, model_dir, settings, device="cuda", codec_dir=None, code_dir=None):
        self.model_dir = str(model_dir)
        self.codec_dir = str(codec_dir) if codec_dir else None
        self.code_dir = str(code_dir) if code_dir else None
        self.settings = dict(settings)
        self.device = device
        self.sample_rate = None

    def load(self):
        raise NotImplementedError

    def prepare_reference(self, ref: Reference):
        """Return whatever `synthesize` wants; the runner times and caches it."""
        return ref

    def synthesize(self, req: Request, ref) -> np.ndarray:
        """Return float32 audio shaped (samples,) or (samples, channels)."""
        raise NotImplementedError

    def stream(self, req: Request, ref) -> Iterator[np.ndarray]:
        """Yield audio while it is generated. Not for chunking finished audio."""
        raise Unsupported("no incremental synthesis in this package")

    def style_text(self, req: Request) -> Optional[str]:
        return self.settings.get("styles", {}).get(req.style)

    def seed(self, seed):
        import torch

        torch.manual_seed(seed)
        np.random.seed(seed)


def to_numpy(x):
    """Tensor or array -> float32 (samples,) or (samples, channels)."""
    if hasattr(x, "detach"):
        x = x.detach().float().cpu().numpy()
    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.ndim == 2 and x.shape[0] < x.shape[1]:
        x = x.T
    return x
