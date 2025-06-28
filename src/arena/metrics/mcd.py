"""Mel-Cepstral Distortion (MCD).

This is the dB-scaled MCD on 13 MFCCs, DTW-free, as used in most codec papers.
"""
from __future__ import annotations

import math

import torch
import torchaudio


_MFCC_CACHE: dict[tuple[int, int], torchaudio.transforms.MFCC] = {}


def _mfcc(sr: int, n_mfcc: int = 13) -> torchaudio.transforms.MFCC:
    key = (sr, n_mfcc)
    if key not in _MFCC_CACHE:
        _MFCC_CACHE[key] = torchaudio.transforms.MFCC(
            sample_rate=sr,
            n_mfcc=n_mfcc,
            melkwargs={
                # ~25 ms window / 10 ms hop at both 16k and 24k
                "n_fft": max(512, int(0.025 * sr)),
                "hop_length": max(128, int(0.010 * sr)),
                "n_mels": 40,
                "center": True,
            },
        )
    return _MFCC_CACHE[key]


def mcd(ref: torch.Tensor, deg: torch.Tensor, sr: int, n_mfcc: int = 13,
        skip_c0: bool = True) -> float:
    """MCD in dB between aligned waveforms (no DTW).

    Both inputs must be same sample rate. Length is trimmed to min.
    """
    mfcc = _mfcc(sr, n_mfcc).to(ref.device)
    if ref.dim() == 1:
        ref = ref.unsqueeze(0)
    if deg.dim() == 1:
        deg = deg.unsqueeze(0)
    # [C, T]
    a = mfcc(ref.float()).squeeze(0)
    b = mfcc(deg.float()).squeeze(0)
    t = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :t], b[..., :t]
    if skip_c0:
        a, b = a[1:, :], b[1:, :]
    diff = (a - b) ** 2
    # Kubichek 1993:  MCD = (10/ln10) * sqrt(2 * sum_k (c_ref - c_deg)^2)
    per_frame = (10.0 / math.log(10.0)) * torch.sqrt(2.0 * diff.sum(dim=0))
    return float(per_frame.mean().item())
