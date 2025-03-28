"""Plotting helpers — kept optional so matplotlib is a soft dependency."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .runner import UttResult


def _lazy_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def rate_distortion(results: Iterable[UttResult], metric: str,
                    bitrate_key: str = "bitrate_bps",
                    codec_meta: dict | None = None,
                    out_path: str | Path = "reports/rd_curve.png") -> Path:
    """Scatter codec points in (bitrate, metric)-space.

    `codec_meta` must be a {codec_name: {'bitrate_bps': float}} — produced by
    the adapter's `describe()` during the run (pipe it through report.aggregate).
    """
    plt = _lazy_plt()
    codec_meta = codec_meta or {}

    from collections import defaultdict
    ys_by_codec = defaultdict(list)
    for r in results:
        v = r.metrics.get(metric)
        if v is None or v != v:
            continue
        ys_by_codec[r.codec].append(v)

    fig, ax = plt.subplots(figsize=(6, 4))
    for codec, vals in sorted(ys_by_codec.items()):
        br = codec_meta.get(codec, {}).get(bitrate_key)
        if br is None or not vals:
            continue
        mean = sum(vals) / len(vals)
        ax.scatter([br / 1000.0], [mean], s=45)
        ax.annotate(codec, (br / 1000.0, mean), fontsize=8, alpha=0.8,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("bitrate (kbps)")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def radar(summary: dict, metrics: list[str], out_path: str | Path = "reports/radar.png") -> Path:
    """Radar chart over a handful of metrics for all codecs."""
    import math

    plt = _lazy_plt()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    codecs = sorted(summary.keys())
    angles = [2 * math.pi * i / len(metrics) for i in range(len(metrics))]
    angles += [angles[0]]  # close polygon

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
    for codec in codecs:
        vals = []
        for m in metrics:
            d = summary[codec].get(m)
            vals.append(d["mean"] if d else 0.0)
        # min-max normalize per metric across codecs so shapes are comparable
        vals += [vals[0]]
        ax.plot(angles, vals, label=codec, linewidth=1.2)
        ax.fill(angles, vals, alpha=0.07)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
