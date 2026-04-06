# Speech Codec Arena 🎙️

![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> A side-by-side harness for neural speech codecs. Pick a list of codecs, point it at some audio, get a table.

I kept banging my head against the fact that every speech-LM paper reports codec quality on a slightly different slice of data, at a slightly different bitrate, with a slightly different PESQ implementation. This repo is my attempt to compare them on the same footing.

## What's in the box

- Thin adapters around a handful of codecs — EnCodec, DAC, Mimi, SpeechTokenizer — behind a common `encode` / `decode` interface.
- Metrics: PESQ (wb), STOI, MCD-13, WavLM-SV speaker similarity, effective bitrate, entropy bitrate, real-time factor.
- A tiny runner that loops over `(codec, utterance)`, aligns the reconstruction, and dumps per-utterance JSONL + a summary table.
- Radar and rate–distortion plots.
- Config-driven; no code changes to add a new codec variant.

## Install

```bash
# core
pip install -e .

# codec extras — each is optional
pip install encodec                 # for EnCodec
pip install descript-audio-codec    # for DAC
pip install speechtokenizer         # for SpeechTokenizer
# Mimi ships via transformers (already in base deps)
```

If you want PESQ / STOI metrics:

```bash
pip install pesq pystoi
```

## Quick start

```bash
# 1. grab a small test set
bash scripts/download_librispeech.sh

# 2. run the default arena
bash scripts/run_default.sh

# 3. make plots from an existing run
python -m arena report --run runs/arena-default
```

The default config (`configs/arena.yaml`) runs EnCodec at 1.5 / 6 kbps and DAC @ 8 codebooks on 64 utterances from LibriSpeech dev-clean. It should finish in a few minutes on a single GPU.

## Writing your own config

```yaml
codecs:
  - kind: encodec
    sample_rate: 24000
    bandwidth: 6.0
  - kind: dac
    sample_rate: 24000
    n_codebooks: 8
  - kind: mimi
    n_codebooks: 8

dataset:
  kind: librispeech
  root: data/raw/LibriSpeech
  split: test-clean
  max_samples: 200
  min_duration: 2.0
  max_duration: 12.0

metrics: [pesq, stoi, mcd, speaker_sim]
output: { dir: runs/my-run }
```

Bring-your-own-metric: register a callable somewhere in your code, then reference it by name in the config.

```python
# my_pkg/my_metric.py
import torch
from arena.metrics.registry import register

@register("sdr")
def sdr(ref: torch.Tensor, deg: torch.Tensor, sr: int) -> float:
    n = min(ref.shape[-1], deg.shape[-1])
    ref, deg = ref[..., :n], deg[..., :n]
    noise = ref - deg
    return 10 * torch.log10((ref ** 2).sum() / (noise ** 2).sum().clamp_min(1e-10)).item()
```

## Notes on fairness

A few calls that aren't obvious:

- **Level normalization.** Inputs are RMS-normalized to -23 LUFS-ish before encoding. Cheap but consistent; swap in `pyloudnorm` if you care about BS.1770.
- **Length alignment.** Some codecs pad input to their frame size; reconstructions are trimmed to the source length before scoring.
- **Speaker similarity.** Cosine of WavLM-base-plus-sv pooled embeddings (frozen). There's some debate about whether this correlates with perceptual similarity for codec artifacts; take the absolute value with a grain of salt, the ordering across codecs is what matters.

## Status

- [x] EnCodec, DAC, Mimi, SpeechTokenizer adapters
- [x] PESQ / STOI / MCD / SpkSim metrics
- [x] Radar + R-D plots
- [x] Pluggable custom metrics
- [x] Chunked runner for long-form audio
- [ ] Automatic bitrate sweeps for variable-bitrate codecs
- [ ] Audio-LM downstream eval hooks (WER after TTS round-trip)
- [ ] LibriTTS / EARS support

## License

MIT. See `LICENSE`.
