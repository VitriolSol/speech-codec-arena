"""Aggregation + rendering of arena results."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, List

from .runner import UttResult


def aggregate(results: Iterable[UttResult]) -> dict:
    per_codec: dict[str, dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        per_codec[r.codec]["duration_s"].append(r.duration_s)
        per_codec[r.codec]["encode_s"].append(r.encode_s)
        per_codec[r.codec]["decode_s"].append(r.decode_s)
        for k, v in r.metrics.items():
            if isinstance(v, (int, float)):
                per_codec[r.codec][k].append(float(v))

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for codec, buckets in per_codec.items():
        summary[codec] = {}
        for metric, values in buckets.items():
            values = [v for v in values if v == v]  # drop NaN
            if not values:
                continue
            summary[codec][metric] = {
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                "n": len(values),
            }
    return summary


def dump_jsonl(results: Iterable[UttResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")


def to_markdown_table(summary: dict, metrics: List[str], digits: int = 3) -> str:
    head = ["codec"] + metrics
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(head)) + "|"]
    for codec, by_metric in sorted(summary.items()):
        row = [codec]
        for m in metrics:
            entry = by_metric.get(m)
            row.append(f"{entry['mean']:.{digits}f}" if entry else "—")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
