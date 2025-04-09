"""Runs a list of codecs over a corpus and collects per-utterance metrics."""
from __future__ import annotations

import gc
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


def _chunk_encode_decode(adapter: CodecAdapter, wav: torch.Tensor, sr: int,
                         chunk_s: float = 30.0):
    """Encode-then-decode possibly-long audio in chunks, preserving lengths.

    Avoids OOM on long clips. Bounds memory to ~`chunk_s` seconds of audio.
    """
    t0 = time.perf_counter()
    n = int(chunk_s * sr)
    total = wav.shape[-1]
    enc_t = 0.0
    dec_t = 0.0
    recon_parts: list[torch.Tensor] = []
    for start in range(0, total, n):
        piece = wav[..., start:start + n]
        s = time.perf_counter()
        codes = adapter.encode(piece)
        enc_t += time.perf_counter() - s
        s = time.perf_counter()
        piece_recon = adapter.decode(codes)
        dec_t += time.perf_counter() - s
        # match chunk length
        pl = piece.shape[-1]
        piece_recon = piece_recon[..., :pl]
        recon_parts.append(piece_recon.cpu())
    recon = torch.cat(recon_parts, dim=-1)
    return recon, enc_t, dec_t


def run_one_codec(adapter: CodecAdapter, corpus: AudioCorpus,
                  metric_fns: Dict[str, MetricFn],
                  normalize: bool = True,
                  chunk_s: float = 30.0) -> List[UttResult]:
    adapter.load()
    target_sr = adapter.info.sample_rate

    results: List[UttResult] = []
    for sample in tqdm(corpus, desc=adapter.info.name):
        wav, sr = load_wav(sample.path, target_sr=target_sr, mono=True)
        if normalize:
            wav = lufs_normalize(wav)
        dur = wav.shape[-1] / sr

        recon, t_enc, t_dec = _chunk_encode_decode(adapter, wav, sr, chunk_s=chunk_s)

        # align lengths
        n = min(wav.shape[-1], recon.shape[-1])
        ref = wav[..., :n]
        hyp = recon[..., :n]

        per = {}
        for name, fn in metric_fns.items():
            try:
                per[name] = float(fn(ref, hyp, sr))
            except Exception as e:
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

    # free adapter between codecs to avoid GPU piling up
    try:
        del adapter.model
    except AttributeError:
        pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return results


def run_arena(adapters: Sequence[CodecAdapter], corpus: AudioCorpus,
              metric_fns: Dict[str, MetricFn], chunk_s: float = 30.0) -> List[UttResult]:
    all_results: List[UttResult] = []
    for adapter in adapters:
        all_results.extend(run_one_codec(adapter, corpus, metric_fns, chunk_s=chunk_s))
    return all_results
