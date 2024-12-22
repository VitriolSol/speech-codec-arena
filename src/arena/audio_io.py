from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf
import torch


def load_wav(path: str | Path, target_sr: int | None = None, mono: bool = True) -> Tuple[torch.Tensor, int]:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    # wav: [T, C]
    if mono and wav.shape[1] > 1:
        wav = wav.mean(axis=1, keepdims=True)
    wav_t = torch.from_numpy(wav.T).contiguous()  # [C, T]
    if target_sr is not None and sr != target_sr:
        wav_t = _resample(wav_t, sr, target_sr)
        sr = target_sr
    return wav_t, sr


def save_wav(path: str | Path, wav: torch.Tensor, sr: int) -> None:
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    arr = wav.detach().cpu().numpy().T  # [T, C]
    sf.write(str(path), arr, sr)


def _resample(wav: torch.Tensor, sr: int, target_sr: int) -> torch.Tensor:
    import torchaudio
    return torchaudio.functional.resample(wav, sr, target_sr)


def rms(wav: torch.Tensor) -> float:
    return float(torch.sqrt((wav.float() ** 2).mean()).item())


def lufs_normalize(wav: torch.Tensor, target_lufs: float = -23.0) -> torch.Tensor:
    """RMS-based level match; not full BS.1770, adequate for pairwise eval."""
    cur_rms = rms(wav) + 1e-9
    target_rms = 10 ** (target_lufs / 20.0)
    gain = target_rms / cur_rms
    # avoid gain blow-up on near-silent clips
    gain = min(gain, 32.0)
    return wav * gain
