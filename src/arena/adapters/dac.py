import torch

from .base import CodecAdapter, CodecInfo


class DACAdapter(CodecAdapter):
    """Descript Audio Codec. https://github.com/descriptinc/descript-audio-codec"""

    SR_TO_TAG = {
        16000: "16khz",
        24000: "24khz",
        44100: "44khz",
    }

    def __init__(self, sample_rate: int = 24000, n_codebooks: int = 32, device: str = "cpu"):
        super().__init__(device=device)
        self.sample_rate = sample_rate
        self.n_codebooks_req = n_codebooks
        self.model = None
        self.info = CodecInfo(
            name=f"dac-{sample_rate // 1000}k-n{n_codebooks}",
            sample_rate=sample_rate,
            n_codebooks=n_codebooks,
            codebook_size=1024,
            frame_rate_hz=float("nan"),  # filled after load
            bitrate_bps=None,
            notes="Descript Audio Codec (Kumar et al., 2023)",
        )

    def load(self) -> None:
        import dac

        tag = self.SR_TO_TAG.get(self.sample_rate)
        if tag is None:
            raise ValueError(f"DAC does not ship {self.sample_rate} Hz checkpoints")
        model_path = dac.utils.download(model_type=tag)
        self.model = dac.DAC.load(model_path).to(self.device)
        self.model.eval()
        # populate frame rate + bitrate after load
        hop = self.model.hop_length
        fr = self.sample_rate / hop
        self.info.frame_rate_hz = fr
        # DAC codebook entropy ~ log2(1024) = 10 bits
        self.info.bitrate_bps = fr * self.n_codebooks_req * 10.0

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        if wav.dim() == 2:
            wav = wav.unsqueeze(0)
        wav = wav.to(self.device)
        # dac.preprocess expects (B, 1, T)
        wav = self.model.preprocess(wav, self.sample_rate)
        _, codes, _, _, _ = self.model.encode(wav, n_quantizers=self.n_codebooks_req)
        return codes.squeeze(0)  # [n_q, T']

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        assert self.model is not None
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        z, _, _ = self.model.quantizer.from_codes(codes)
        wav = self.model.decode(z)
        return wav.squeeze(0)
