import torch

from .base import CodecAdapter, CodecInfo


class EncodecAdapter(CodecAdapter):
    """Wraps Meta's EnCodec via the `encodec` package.

    Note: make sure the chosen bandwidth matches the model's supported set
    (1.5, 3.0, 6.0, 12.0, 24.0 kbps for the 24kHz model).
    """

    def __init__(self, bandwidth: float = 6.0, sample_rate: int = 24000, device: str = "cpu"):
        super().__init__(device=device)
        self.bandwidth = bandwidth
        self.sample_rate = sample_rate
        self.model = None
        self.info = CodecInfo(
            name=f"encodec-{sample_rate // 1000}k-{bandwidth:g}kbps",
            sample_rate=sample_rate,
            n_codebooks=-1,
            codebook_size=1024,
            frame_rate_hz=sample_rate / 320.0,  # encodec stride
            bitrate_bps=bandwidth * 1000.0,
            notes="Meta EnCodec (Defossez et al., 2022)",
        )

    def load(self) -> None:
        from encodec import EncodecModel

        if self.sample_rate == 24000:
            m = EncodecModel.encodec_model_24khz()
        elif self.sample_rate == 48000:
            m = EncodecModel.encodec_model_48khz()
        else:
            raise ValueError(f"unsupported sr={self.sample_rate}; encodec ships 24k / 48k")
        m.set_target_bandwidth(self.bandwidth)
        m = m.to(self.device)
        m.eval()
        self.model = m
        # fill in n_codebooks after loading
        self.info.n_codebooks = int(self.model.quantizer.get_num_quantizers_for_bandwidth(
            self.model.frame_rate, self.bandwidth
        ))

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        assert self.model is not None, "call load() first"
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.dim() == 2:
            wav = wav.unsqueeze(0)  # [1, C, T]
        wav = wav.to(self.device)
        encoded = self.model.encode(wav)
        codes = torch.cat([c[0] for c in encoded], dim=-1)  # [1, n_q, T']
        return codes.squeeze(0)

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        assert self.model is not None, "call load() first"
        if codes.dim() == 2:
            codes = codes.unsqueeze(0)
        frames = [(codes, None)]
        wav = self.model.decode(frames)
        return wav.squeeze(0)
