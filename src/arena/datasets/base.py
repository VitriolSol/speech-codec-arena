from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional


@dataclass
class AudioSample:
    utt_id: str
    path: str
    speaker: Optional[str] = None
    text: Optional[str] = None
    duration: Optional[float] = None


class AudioCorpus:
    """A tiny abstraction over a list of audio files with optional metadata.

    We don't inherit from torch.utils.data.Dataset here — the arena loads
    things eagerly because evaluation batches are small anyway.
    """

    def __init__(self, samples: List[AudioSample], name: str = ""):
        self.samples = samples
        self.name = name

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[AudioSample]:
        return iter(self.samples)

    def head(self, n: int) -> "AudioCorpus":
        return AudioCorpus(self.samples[:n], name=f"{self.name}[:{n}]")

    def filter_duration(self, min_s: float = 1.0, max_s: float = 30.0) -> "AudioCorpus":
        def ok(s: AudioSample) -> bool:
            if s.duration is None:
                return True
            return min_s <= s.duration <= max_s
        return AudioCorpus([s for s in self.samples if ok(s)], name=self.name)


def scan_directory(root: str | Path, exts=(".wav", ".flac")) -> List[AudioSample]:
    root = Path(root)
    out: List[AudioSample] = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in exts:
            out.append(AudioSample(utt_id=p.stem, path=str(p)))
    return out
