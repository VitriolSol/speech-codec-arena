from math import log2

import torch


def effective_bitrate(codes: torch.Tensor, audio_seconds: float, codebook_size: int) -> float:
    """Bits-per-second actually consumed by `codes` for `audio_seconds` of input.

    codes: [n_q, T'] integer tensor.
    """
    if audio_seconds <= 0:
        return 0.0
    n_q, t = codes.shape
    bits_per_token = log2(codebook_size)
    return (n_q * t * bits_per_token) / audio_seconds


def entropy_bitrate(codes: torch.Tensor, audio_seconds: float, codebook_size: int) -> float:
    """Upper-bound 'ideal' bitrate if codes were entropy-coded.

    Useful context when comparing adaptive vs fixed codecs.
    """
    if audio_seconds <= 0:
        return 0.0
    n_q, t = codes.shape
    total_bits = 0.0
    for q in range(n_q):
        counts = torch.bincount(codes[q].flatten(), minlength=codebook_size).float()
        probs = counts / counts.sum().clamp(min=1)
        # ignore zero-prob tokens (log(0) * 0 = 0 in entropy)
        nz = probs > 0
        H = -(probs[nz] * torch.log2(probs[nz])).sum().item()
        total_bits += H * t
    return total_bits / audio_seconds
