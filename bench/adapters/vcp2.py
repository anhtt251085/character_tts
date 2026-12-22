from .base import Adapter, to_numpy


class Vcp2(Adapter):
    streaming = True
    uses_ref_text = True

    def load(self):
        from voxcpm import VoxCPM

        self.model = VoxCPM(
            voxcpm_model_path=self.model_dir,
            zipenhancer_model_path=None,
            enable_denoiser=False,
            optimize=self.device.startswith("cuda"),
            device=self.device,
        )
        self.sample_rate = self.model.tts_model.sample_rate

    def _kwargs(self, req, ref):
        # The documented control prefix belongs to controllable cloning, which
        # takes the reference alone. Continuation from a transcript would make
        # the prefix part of the spoken text, so styled requests drop it.
        style = self.style_text(req)
        s = self.settings
        kw = dict(
            text=f"({style}){req.text}" if style else req.text,
            reference_wav_path=ref.path if ref else None,
            seed=req.seed,
            **{k: s[k] for k in ("cfg_value", "inference_timesteps", "normalize", "denoise", "retry_badcase")},
        )
        if ref and req.use_ref_text and ref.text and not style:
            kw.update(prompt_wav_path=ref.path, prompt_text=ref.text)
        return kw

    def synthesize(self, req, ref):
        return to_numpy(self.model.generate(**self._kwargs(req, ref)))

    def stream(self, req, ref):
        for chunk in self.model.generate_streaming(**self._kwargs(req, ref)):
            yield to_numpy(chunk)
