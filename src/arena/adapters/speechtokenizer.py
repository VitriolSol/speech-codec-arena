"""Wrapper for SpeechTokenizer (Zhang et al., 2023).

Assumes the pretrained checkpoint directory has a `config.json` and
`SpeechTokenizer.pt` (standard release layout on HF).
"""
from pathlib import Path

import torch

from .base import CodecAdapter, CodecInfo


class SpeechTokenizerAdapter(CodecAdapter):

    def __init__(self, ckpt_dir: str | Path, device: str = "cpu", n_codebooks: int = 8):
        super().__init__(device=device)
        self.ckpt_dir = Path(ckpt_dir)
        self.n_codebooks_req = n_codebooks
        self.model = None
        self.info = CodecInfo(
            name=f"speechtokenizer-n{n_codebooks}",
            sample_rate=16000,  # stock release
            n_codebooks=n_codebooks,
            codebook_size=1024,
            frame_rate_hz=50.0,  # 16k / 320
            bitrate_bps=50.0 * n_codebooks * 10.0,  # log2(1024)
            notes="SpeechTokenizer: Unified Speech Tokenizer (Zhang et al., 2023)",
        )

    def load(self) -> None:
        from speechtokenizer import SpeechTokenizer

        cfg = self.ckpt_dir / "config.json"
        ckpt = self.ckpt_dir / "SpeechTokenizer.pt"
        if not cfg.exists() or not ckpt.exists():
            raise FileNotFoundError(f"missing config.json or SpeechTokenizer.pt under {self.ckpt_dir}")
        self.model = SpeechTokenizer.load_from_checkpoint(str(cfg), str(ckpt))
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        if wav.dim() == 2:
            wav = wav.unsqueeze(0)
        wav = wav.to(self.device)
        codes = self.model.encode(wav)  # [n_q, B, T']
        codes = codes[: self.n_codebooks_req]
        return codes.squeeze(1)  # [n_q, T']

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        if codes.dim() == 2:
            codes = codes.unsqueeze(1)  # [n_q, 1, T']
        wav = self.model.decode(codes)
        return wav.squeeze(0)
