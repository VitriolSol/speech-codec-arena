"""Speaker similarity via WavLM-Base-Plus-SV embeddings.

Following the convention used by most speech-LM papers: cosine similarity of
x-vectors / ECAPA embeddings. We use WavLM here because it's in the
transformers library and doesn't need a heavy speechbrain install.
"""
from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F
import torchaudio


@lru_cache(maxsize=2)
def _load_embedder(device: str = "cpu"):
    from transformers import AutoFeatureExtractor, AutoModel
    model_id = "microsoft/wavlm-base-plus-sv"
    fe = AutoFeatureExtractor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    return fe, model


def _embed(wav: torch.Tensor, sr: int, device: str = "cpu") -> torch.Tensor:
    if wav.dim() > 1:
        wav = wav.mean(dim=0)
    if sr != 16000:
        wav = torchaudio.functional.resample(wav.unsqueeze(0), sr, 16000).squeeze(0)
    fe, model = _load_embedder(device)
    inputs = fe(wav.cpu().numpy(), sampling_rate=16000, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
    # pooled embedding: use the model's output `embeddings` if present else mean
    if hasattr(out, "embeddings") and out.embeddings is not None:
        emb = out.embeddings
    else:
        emb = out.last_hidden_state.mean(dim=1)
    return F.normalize(emb.squeeze(0), dim=-1)


def speaker_similarity(ref: torch.Tensor, deg: torch.Tensor, sr: int,
                       device: str = "cpu") -> float:
    e_ref = _embed(ref, sr, device=device)
    e_deg = _embed(deg, sr, device=device)
    return float(torch.dot(e_ref, e_deg).item())
