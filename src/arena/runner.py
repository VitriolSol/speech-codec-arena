"""Runs a list of codecs over a corpus and collects per-utterance metrics.

This file is intentionally simple — plug in metrics via `metric_fns`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import torch
from tqdm import tqdm

from .adapters.base import CodecAdapter
from .audio_io import load_wav, lufs_normalize
from .datasets.base import AudioCorpus


MetricFn = Callable[[torch.Tensor, torch.Tensor, int], float]


@dataclass
class UttResult:
    utt_id: str
    codec: str
    duration_s: float
    encode_s: float
    decode_s: float
    metrics: Dict[str, float] = field(default_factory=dict)


def run_one_codec(adapter: CodecAdapter, corpus: AudioCorpus,
                  metric_fns: Dict[str, MetricFn],
                  normalize: bool = True) -> List[UttResult]:
    adapter.load()
    target_sr = adapter.info.sample_rate

    results: List[UttResult] = []
    for sample in tqdm(corpus, desc=adapter.info.name):
        wav, sr = load_wav(sample.path, target_sr=target_sr, mono=True)
        if normalize:
            wav = lufs_normalize(wav)
        dur = wav.shape[-1] / sr

        t0 = time.perf_counter()
        codes = adapter.encode(wav)
        t_enc = time.perf_counter() - t0

        t0 = time.perf_counter()
        recon = adapter.decode(codes)
        t_dec = time.perf_counter() - t0

        # align lengths so metrics can be computed
        n = min(wav.shape[-1], recon.shape[-1])
        ref = wav[..., :n].to(recon.device)
        hyp = recon[..., :n]

        per = {}
        for name, fn in metric_fns.items():
            try:
                per[name] = float(fn(ref, hyp, sr))
            except Exception as e:  # a failed metric shouldn't kill the run
                per[name] = float("nan")
                per[f"{name}_err"] = type(e).__name__
        results.append(UttResult(
            utt_id=sample.utt_id,
            codec=adapter.info.name,
            duration_s=dur,
            encode_s=t_enc,
            decode_s=t_dec,
            metrics=per,
        ))
    return results


def run_arena(adapters: Sequence[CodecAdapter], corpus: AudioCorpus,
              metric_fns: Dict[str, MetricFn]) -> List[UttResult]:
    all_results: List[UttResult] = []
    for adapter in adapters:
        all_results.extend(run_one_codec(adapter, corpus, metric_fns))
    return all_results
