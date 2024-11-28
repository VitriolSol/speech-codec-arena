"""Minimal LibriSpeech loader.

We assume the standard layout:
  <root>/<split>/<speaker>/<chapter>/<utt>.flac
  <root>/<split>/<speaker>/<chapter>/<speaker>-<chapter>.trans.txt

Only reads .trans.txt if present — missing transcripts are tolerated.
"""
from pathlib import Path
from typing import Optional

import soundfile as sf

from .base import AudioCorpus, AudioSample


def load_librispeech(root: str | Path, split: str = "dev-clean",
                     max_samples: Optional[int] = None) -> AudioCorpus:
    root = Path(root) / split
    if not root.exists():
        raise FileNotFoundError(f"LibriSpeech split not found: {root}")

    samples = []
    for spk_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for chapter_dir in sorted(p for p in spk_dir.iterdir() if p.is_dir()):
            trans_file = chapter_dir / f"{spk_dir.name}-{chapter_dir.name}.trans.txt"
            trans_map: dict[str, str] = {}
            if trans_file.exists():
                for line in trans_file.read_text().splitlines():
                    uid, _, text = line.partition(" ")
                    trans_map[uid] = text
            for audio_path in sorted(chapter_dir.glob("*.flac")):
                utt_id = audio_path.stem
                try:
                    info = sf.info(str(audio_path))
                    dur = info.frames / info.samplerate
                except Exception:
                    dur = None
                samples.append(AudioSample(
                    utt_id=utt_id,
                    path=str(audio_path),
                    speaker=spk_dir.name,
                    text=trans_map.get(utt_id),
                    duration=dur,
                ))
                if max_samples is not None and len(samples) >= max_samples:
                    return AudioCorpus(samples, name=f"librispeech-{split}")
    return AudioCorpus(samples, name=f"librispeech-{split}")
