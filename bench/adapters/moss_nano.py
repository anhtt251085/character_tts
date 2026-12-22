import tempfile

from .base import Adapter, Unsupported, to_numpy


class MossNano(Adapter):
    streaming = True

    def load(self):
        import torch
        from transformers import AutoModelForCausalLM

        cuda = self.device.startswith("cuda")
        self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, trust_remote_code=True)
        self.model.to(device=self.device, dtype=torch.bfloat16 if cuda else torch.float32)
        self.model._set_attention_implementation("sdpa")
        self.model.eval()
        self.sample_rate = 48000

    def _kwargs(self, req, ref, tmp):
        if not ref:
            raise Unsupported("voice_clone mode needs a reference")
        self.seed(req.seed)
        return dict(
            text=req.text, output_audio_path=f"{tmp}/out.wav", mode="voice_clone",
            prompt_audio_path=ref.path, audio_tokenizer_type="moss-audio-tokenizer-nano",
            audio_tokenizer_pretrained_name_or_path=self.codec_dir, device=self.device,
            do_sample=True, use_kv_cache=True, **self.settings,
        )

    def synthesize(self, req, ref):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.model.inference(**self._kwargs(req, ref, tmp))
            self.sample_rate = int(out["sample_rate"])
            return to_numpy(out["waveform"])

    def stream(self, req, ref):
        with tempfile.TemporaryDirectory() as tmp:
            for event in self.model.inference_stream(**self._kwargs(req, ref, tmp)):
                if event["type"] == "audio":
                    self.sample_rate = int(event["sample_rate"])
                    yield to_numpy(event["waveform"])
