"""Minimal VCTK loader.

Assumes the layout:
  <root>/wav48_silence_trimmed/<speaker>/<utt>_mic1.flac
  <root>/txt/<speaker>/<utt>.txt    (optional)

If your copy uses the older wav48 layout, just pass the right `audio_subdir`.
"""
from pathlib import Path
from typing import Optional

import soundfile as sf

from .base import AudioCorpus, AudioSample


def load_vctk(root: str | Path, audio_subdir: str = "wav48_silence_trimmed",
              mic: str = "mic1", max_samples: Optional[int] = None,
              speakers: Optional[list[str]] = None) -> AudioCorpus:
    root = Path(root)
    audio_root = root / audio_subdir
    txt_root = root / "txt"
    if not audio_root.exists():
        raise FileNotFoundError(f"audio root missing: {audio_root}")

    samples: list[AudioSample] = []
    spk_dirs = sorted(p for p in audio_root.iterdir() if p.is_dir())
    if speakers:
        wanted = set(speakers)
        spk_dirs = [p for p in spk_dirs if p.name in wanted]

    for spk_dir in spk_dirs:
        for audio_path in sorted(spk_dir.glob(f"*_{mic}.flac")):
            utt_id = audio_path.stem.replace(f"_{mic}", "")
            text = None
            txt_file = txt_root / spk_dir.name / f"{utt_id}.txt"
            if txt_file.exists():
                text = txt_file.read_text().strip()
            try:
                info = sf.info(str(audio_path))
                dur = info.frames / info.samplerate
            except Exception:
                dur = None
            samples.append(AudioSample(
                utt_id=utt_id,
                path=str(audio_path),
                speaker=spk_dir.name,
                text=text,
                duration=dur,
            ))
            if max_samples is not None and len(samples) >= max_samples:
                return AudioCorpus(samples, name="vctk")
    return AudioCorpus(samples, name="vctk")
