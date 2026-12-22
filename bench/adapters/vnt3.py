import os

from .base import Adapter, to_numpy

SAMPLING = ("temperature", "top_k", "top_p", "repetition_penalty")


class Vnt3(Adapter):
    streaming = True

    def load(self):
        # The SDK trusts remote code only for the Hub id of its codec. We pass a
        # pinned local snapshot of that same repo, so opt in explicitly.
        os.environ.setdefault("VIENEU_TRUST_REMOTE_CODE", "1")
        from vieneu import Vieneu

        self.model = Vieneu(
            mode="v3turbo",
            backbone_repo=self.model_dir,
            moss_tokenizer=self.codec_dir,
            backend="pytorch",  # the ranked GPU path, also on CPU smoke runs
            device=self.device,
            babble_retries=self.settings["babble_retries"],
        )
        self.sample_rate = self.model.sample_rate

    def _kwargs(self, req, ref):
        kw = {k: self.settings[k] for k in SAMPLING}
        kw["apply_watermark"] = False  # compare codecs, not an optional add-on
        if ref:
            kw.update(ref_audio=ref.path, denoise=self.settings["denoise"])
        return kw

    def prepare_reference(self, ref):
        if ref:
            self.model.encode_reference(ref.path, denoise=self.settings["denoise"])  # SDK caches by content
        return ref

    def synthesize(self, req, ref):
        self.seed(req.seed)
        return to_numpy(self.model.infer(req.text, **self._kwargs(req, ref)))

    def stream(self, req, ref):
        self.seed(req.seed)
        for chunk in self.model.infer_stream(req.text, **self._kwargs(req, ref)):
            yield to_numpy(chunk)
