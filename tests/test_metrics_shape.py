"""Shape / sanity checks on metric functions.

These don't require any codec — they only test math on synthetic audio.
"""
import math

import numpy as np
import torch

from arena.metrics.bitrate import effective_bitrate, entropy_bitrate
from arena.metrics.mcd import mcd


def _sine(sr: int = 16000, f: float = 440.0, dur: float = 1.0) -> torch.Tensor:
    t = torch.linspace(0, dur, int(sr * dur))
    return torch.sin(2 * math.pi * f * t).unsqueeze(0)


def test_effective_bitrate_matches_formula():
    codes = torch.zeros(8, 50, dtype=torch.long)  # 8 codebooks, 50 frames, 1 second
    br = effective_bitrate(codes, audio_seconds=1.0, codebook_size=1024)
    # 8 * 50 * log2(1024) = 8 * 50 * 10 = 4000 bits/s
    assert abs(br - 4000) < 1e-6


def test_entropy_bitrate_le_effective():
    codes = torch.randint(0, 512, (4, 100), dtype=torch.long)
    cs = 1024
    eff = effective_bitrate(codes, 2.0, cs)
    ent = entropy_bitrate(codes, 2.0, cs)
    assert ent <= eff + 1e-3  # entropy can't exceed fixed-code rate


def test_mcd_zero_on_identity():
    x = _sine()
    val = mcd(x, x, sr=16000)
    # same waveform => distortion should be ~0 (float rounding)
    assert val < 1e-3
