"""Example: register a custom metric and run the arena with it.

Run:
    PYTHONPATH=src python examples/custom_metric.py
"""
import torch

from arena.metrics.registry import register, list_metrics


@register("si_sdr")
def si_sdr(ref: torch.Tensor, deg: torch.Tensor, sr: int) -> float:
    """Scale-invariant SDR. Not codec-specific but useful as a general reconstruction metric."""
    if ref.dim() > 1:
        ref = ref.mean(dim=0)
    if deg.dim() > 1:
        deg = deg.mean(dim=0)
    n = min(ref.shape[-1], deg.shape[-1])
    ref, deg = ref[:n], deg[:n]

    ref = ref - ref.mean()
    deg = deg - deg.mean()

    alpha = torch.dot(deg, ref) / (torch.dot(ref, ref) + 1e-9)
    s_target = alpha * ref
    e_noise = deg - s_target
    ratio = (s_target ** 2).sum() / ((e_noise ** 2).sum() + 1e-9)
    return float(10 * torch.log10(ratio + 1e-9))


if __name__ == "__main__":
    print("registered metrics:", list_metrics())
    # then call `arena run --config ...` with `metrics: [si_sdr]` in the yaml
