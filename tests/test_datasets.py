from pathlib import Path

import numpy as np
import soundfile as sf

from arena.datasets.base import AudioCorpus, AudioSample, scan_directory


def _mk_wav(path: Path, sr: int = 16000, dur: float = 1.5) -> None:
    arr = (np.random.rand(int(sr * dur)) * 2 - 1).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), arr, sr)


def test_scan_directory_roundtrip(tmp_path: Path):
    for name in ["a.wav", "b.flac", "c.txt"]:
        if name.endswith(("wav", "flac")):
            _mk_wav(tmp_path / name)
        else:
            (tmp_path / name).write_text("not audio")
    samples = scan_directory(tmp_path)
    utts = {s.utt_id for s in samples}
    assert utts == {"a", "b"}


def test_filter_duration():
    corpus = AudioCorpus([
        AudioSample(utt_id="short", path="", duration=0.5),
        AudioSample(utt_id="ok", path="", duration=3.0),
        AudioSample(utt_id="long", path="", duration=40.0),
        AudioSample(utt_id="unknown", path="", duration=None),  # kept (no duration info)
    ])
    kept = {s.utt_id for s in corpus.filter_duration(1.0, 30.0)}
    assert kept == {"ok", "unknown"}
