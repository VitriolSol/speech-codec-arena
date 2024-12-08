import time
from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class ThroughputStats:
    rtf: float           # real-time factor; <1 means faster than realtime
    audio_s_per_s: float  # seconds of audio processed per wall second
    n_runs: int


def measure_rtf(fn: Callable[[], torch.Tensor], audio_seconds: float,
                n_warmup: int = 2, n_iters: int = 5) -> ThroughputStats:
    """Generic RTF measurement: `fn` should run one encode/decode cycle."""
    for _ in range(n_warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n_iters
    rtf = dt / audio_seconds if audio_seconds > 0 else float("inf")
    return ThroughputStats(rtf=rtf, audio_s_per_s=1 / rtf if rtf > 0 else 0.0, n_runs=n_iters)
