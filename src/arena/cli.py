"""Command-line entry point: `python -m arena run --config configs/arena.yaml`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from .adapters.base import CodecAdapter
from .datasets.base import AudioCorpus
from .report import aggregate, dump_jsonl, to_markdown_table
from .runner import run_arena
from .utils import device_auto, ensure_dir, seed_everything


def _build_codec(spec: dict, device: str) -> CodecAdapter:
    kind = spec["kind"]
    if kind == "encodec":
        from .adapters.encodec import EncodecAdapter
        return EncodecAdapter(bandwidth=spec.get("bandwidth", 6.0),
                              sample_rate=spec.get("sample_rate", 24000),
                              device=device)
    if kind == "dac":
        from .adapters.dac import DACAdapter
        return DACAdapter(sample_rate=spec.get("sample_rate", 24000),
                          n_codebooks=spec.get("n_codebooks", 8),
                          device=device)
    if kind == "speechtokenizer":
        from .adapters.speechtokenizer import SpeechTokenizerAdapter
        return SpeechTokenizerAdapter(ckpt_dir=spec["ckpt_dir"],
                                      n_codebooks=spec.get("n_codebooks", 8),
                                      device=device)
    if kind == "mimi":
        from .adapters.mimi import MimiAdapter
        return MimiAdapter(n_codebooks=spec.get("n_codebooks", 8), device=device)
    raise ValueError(f"unknown codec kind: {kind}")


def _build_corpus(spec: dict) -> AudioCorpus:
    kind = spec["kind"]
    if kind == "librispeech":
        from .datasets.librispeech import load_librispeech
        corpus = load_librispeech(spec["root"], spec.get("split", "dev-clean"),
                                  max_samples=spec.get("max_samples"))
    elif kind == "vctk":
        from .datasets.vctk import load_vctk
        corpus = load_vctk(spec["root"], max_samples=spec.get("max_samples"))
    else:
        raise ValueError(f"unknown dataset kind: {kind}")
    if "min_duration" in spec or "max_duration" in spec:
        corpus = corpus.filter_duration(spec.get("min_duration", 0.5),
                                        spec.get("max_duration", 30.0))
    return corpus


def _build_metrics(names: list[str]):
    from .metrics.registry import resolve
    return {n: resolve(n) for n in names}


def cmd_run(args: argparse.Namespace) -> int:
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg.get("seed", 1234))
    device = cfg.get("device", "auto")
    if device == "auto":
        device = device_auto()

    adapters = [_build_codec(c, device) for c in cfg["codecs"]]
    corpus = _build_corpus(cfg["dataset"])
    metric_fns = _build_metrics(cfg["metrics"])

    print(f"[arena] {len(adapters)} codec(s), {len(corpus)} utterances, device={device}")

    results = run_arena(adapters, corpus, metric_fns)

    out_dir = ensure_dir(cfg["output"]["dir"])
    dump_jsonl(results, out_dir / "per_utt.jsonl")
    summary = aggregate(results)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    md = to_markdown_table(summary, list(metric_fns.keys()))
    (out_dir / "summary.md").write_text(md + "\n")
    print(md)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    with open(run_dir / "summary.json") as f:
        summary = json.load(f)

    # rebuild codec meta from summary — bitrate is baked in via adapter.describe()
    from .plotting import radar

    metrics = args.metrics.split(",")
    out = radar(summary, metrics, out_path=run_dir / "radar.png")
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    p = argparse.ArgumentParser(prog="arena")
    sub = p.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="run arena from a config file")
    run_p.add_argument("--config", type=Path, required=True)
    run_p.set_defaults(func=cmd_run)

    rep_p = sub.add_parser("report", help="render plots from an existing run")
    rep_p.add_argument("--run", type=Path, required=True)
    rep_p.add_argument("--metrics", default="pesq,stoi,mcd,speaker_sim")
    rep_p.set_defaults(func=cmd_report)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
