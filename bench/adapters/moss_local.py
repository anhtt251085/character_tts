import sys

from .base import LANGUAGE, Adapter, to_numpy


class MossLocal(Adapter):
    streaming = True

    def load(self):
        import torch
        from transformers import AutoModel, AutoProcessor

        cuda = self.device.startswith("cuda")
        if cuda:
            torch.backends.cuda.enable_cudnn_sdp(False)  # upstream README workaround
        attn = "sdpa"
        self.processor = AutoProcessor.from_pretrained(
            self.model_dir,
            trust_remote_code=True,
            codec_path=self.codec_dir,
            codec_weight_dtype=self.settings["codec_weight_dtype"],
            codec_compute_dtype=self.settings["codec_compute_dtype"],
        )
        self.processor.audio_tokenizer = self.processor.audio_tokenizer.to(self.device).eval()
        self.model = AutoModel.from_pretrained(
            self.model_dir, trust_remote_code=True, attn_implementation=attn, dtype=torch.bfloat16
        ).to(self.device).eval()
        self.attn = attn
        self.sample_rate = int(self.processor.model_config.sampling_rate)

    def prepare_reference(self, ref):
        import torch

        if not ref:
            return None
        with torch.inference_mode():
            return ref, self.processor.encode_audios_from_path(ref.path, n_vq=self.model.config.n_vq)[0]

    def synthesize(self, req, ref):
        import torch

        self.seed(req.seed)
        message = self.processor.build_user_message(
            text=req.text,
            reference=[ref[1]] if ref else None,
            language=LANGUAGE[req.lang],
            instruction=self.style_text(req),
        )
        batch = self.processor([[message]], mode="generation")
        s = self.settings
        with torch.inference_mode():
            out = self.model.generate(
                input_ids=batch["input_ids"].to(self.device),
                attention_mask=batch["attention_mask"].to(self.device),
                do_sample=True,
                **{k: v for k, v in s.items() if k.startswith("audio_") or k == "max_new_tokens"},
            )
            decoded = self.processor.decode(out)[0]
        if decoded is None:
            return to_numpy([])
        return to_numpy(decoded.audio_codes_list[0])

    def stream(self, req, ref):
        """Upstream's streaming helper, plus the style instruction it leaves unset."""
        import tempfile

        import torch

        if not hasattr(self, "helper"):
            sys.path.insert(0, f"{self.code_dir}/moss_tts_local_v1.5")
            import streaming

            self.helper, self.prompt_fields = streaming, streaming._build_prompt_fields
        S = self.helper
        style = self.style_text(req)
        S._build_prompt_fields = lambda r: {**self.prompt_fields(r), "instruction": style}
        tok = self.processor.audio_tokenizer
        s = self.settings
        runtime = S.StreamingRuntime(
            model=self.model, processor=self.processor, device=torch.device(self.device),
            tts_device=torch.device(self.device), codec_device=torch.device(self.device),
            dtype=torch.bfloat16, model_dir=self.model_dir, codec_dir=self.codec_dir,
            sample_rate=self.sample_rate, frame_rate=self.sample_rate / float(tok.downsample_rate),
            n_vq=int(self.model.config.n_vq), attn_implementation=self.attn,
            codec_weight_dtype=s["codec_weight_dtype"], codec_compute_dtype=s["codec_compute_dtype"],
        )
        request = S.StreamingRequest(
            text=req.text, mode="voice_clone", prompt_audio_path=ref[0].path if ref else None,
            language=LANGUAGE[req.lang], max_new_frames=s["max_new_tokens"], seed=req.seed,
            temperature=s["audio_temperature"], top_p=s["audio_top_p"], top_k=s["audio_top_k"],
            repetition_penalty=s["audio_repetition_penalty"], codec_chunk_frames=0,
        )
        with tempfile.TemporaryDirectory() as tmp:
            for event in S.synthesize_stream(runtime, request, output_dir=tmp):
                if event.type == "audio":
                    yield to_numpy(event.data["waveform"])
