"""Wrappers around external PESQ / STOI implementations.

Both libraries expect 16k mono float arrays. We resample here so callers
don't have to worry about it.
"""
from __future__ import annotations

import numpy as np
import torch
import torchaudio


def _to_mono_np(wav: torch.Tensor, sr: int, target_sr: int = 16000) -> np.ndarray:
    if wav.dim() > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav.squeeze(0).detach().cpu().numpy().astype(np.float32)


def pesq_score(ref: torch.Tensor, deg: torch.Tensor, sr: int) -> float:
    from pesq import pesq as _pesq

    ref_np = _to_mono_np(ref, sr, 16000)
    deg_np = _to_mono_np(deg, sr, 16000)
    # align lengths - pesq needs them equal
    n = min(ref_np.shape[0], deg_np.shape[0])
    return float(_pesq(16000, ref_np[:n], deg_np[:n], "wb"))


def stoi_score(ref: torch.Tensor, deg: torch.Tensor, sr: int, extended: bool = True) -> float:
    from pystoi import stoi as _stoi

    ref_np = _to_mono_np(ref, sr, 16000)
    deg_np = _to_mono_np(deg, sr, 16000)
    n = min(ref_np.shape[0], deg_np.shape[0])
    return float(_stoi(ref_np[:n], deg_np[:n], 16000, extended=extended))
