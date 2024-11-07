from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class CodecInfo:
    name: str
    sample_rate: int
    n_codebooks: int
    codebook_size: int
    frame_rate_hz: float
    bitrate_bps: Optional[float] = None
    notes: str = ""


class CodecAdapter:
    """Common interface for neural audio codecs.

    Subclasses wrap a concrete codec and expose `encode` / `decode`
    in a shape-consistent way:
        encode(wav[1, T]) -> codes[n_q, T']
        decode(codes[n_q, T']) -> wav[1, T_out]
    """

    info: CodecInfo

    def __init__(self, device: str = "cpu"):
        self.device = device

    def load(self) -> None:
        raise NotImplementedError

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def reconstruct(self, wav: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(wav))

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.info.name,
            "sample_rate": self.info.sample_rate,
            "n_codebooks": self.info.n_codebooks,
            "codebook_size": self.info.codebook_size,
            "frame_rate_hz": self.info.frame_rate_hz,
            "bitrate_bps": self.info.bitrate_bps,
            "notes": self.info.notes,
        }
