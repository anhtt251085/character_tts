from .base import LANGUAGE, Adapter, to_numpy


class Qwen3(Adapter):
    # The qwen-tts package documents `non_streaming_mode=False` as simulated
    # text streaming only, so there is no true first-audio time to measure here.
    uses_ref_text = True

    def load(self):
        import torch
        from qwen_tts import Qwen3TTSModel

        self.model = Qwen3TTSModel.from_pretrained(
            self.model_dir, device_map=self.device, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        self.sample_rate = 24000

    def prepare_reference(self, ref):
        if not ref:
            return None
        both = {"audio_only": self.model.create_voice_clone_prompt(ref_audio=ref.path, x_vector_only_mode=True)}
        if ref.text:
            both["with_text"] = self.model.create_voice_clone_prompt(ref_audio=ref.path, ref_text=ref.text)
        return both

    def synthesize(self, req, ref):
        from .base import Unsupported

        if not ref:
            raise Unsupported("Base checkpoint needs a reference")
        self.seed(req.seed)
        prompt = ref.get("with_text") if req.use_ref_text else None
        wavs, sr = self.model.generate_voice_clone(
            text=req.text, language=LANGUAGE[req.lang],
            voice_clone_prompt=prompt or ref["audio_only"], **self.settings,
        )
        self.sample_rate = sr
        return to_numpy(wavs[0])
