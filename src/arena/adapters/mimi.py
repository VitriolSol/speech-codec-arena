"""Kyutai Mimi adapter via huggingface transformers."""
import torch

from .base import CodecAdapter, CodecInfo


class MimiAdapter(CodecAdapter):

    def __init__(self, model_id: str = "kyutai/mimi", n_codebooks: int = 8, device: str = "cpu"):
        super().__init__(device=device)
        self.model_id = model_id
        self.n_codebooks_req = n_codebooks
        self.model = None
        self.fe = None
        self.info = CodecInfo(
            name=f"mimi-n{n_codebooks}",
            sample_rate=24000,
            n_codebooks=n_codebooks,
            codebook_size=2048,
            frame_rate_hz=12.5,
            bitrate_bps=12.5 * n_codebooks * 11.0,
            notes="Mimi (Kyutai Moshi codec). 12.5 Hz, 8 streams.",
        )

    def load(self) -> None:
        from transformers import AutoFeatureExtractor, MimiModel
        self.fe = AutoFeatureExtractor.from_pretrained(self.model_id)
        self.model = MimiModel.from_pretrained(self.model_id).to(self.device).eval()

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        assert self.model is not None and self.fe is not None
        if wav.dim() == 2:
            wav = wav.squeeze(0)
        inp = self.fe(raw_audio=wav.cpu().numpy(), sampling_rate=self.info.sample_rate,
                      return_tensors="pt")
        inp = {k: v.to(self.device) for k, v in inp.items()}
        out = self.model.encode(**inp, num_quantizers=self.n_codebooks_req)
        codes = out.audio_codes  # [B, n_q, T']
        return codes.squeeze(0)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        out = self.model.decode(codes)
        wav = out.audio_values
        return wav.squeeze(0)
