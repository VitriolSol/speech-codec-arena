"""Small plugin-ish registry so users can register custom metrics without
touching the CLI code. Import your package that calls `register(...)` and
they show up in the config.
"""
from typing import Callable, Dict

MetricFn = Callable

_REGISTRY: Dict[str, MetricFn] = {}


def register(name: str):
    def deco(fn: MetricFn) -> MetricFn:
        if name in _REGISTRY:
            raise ValueError(f"metric {name!r} already registered")
        _REGISTRY[name] = fn
        return fn
    return deco


def get(name: str) -> MetricFn:
    if name not in _REGISTRY:
        raise KeyError(f"unknown metric: {name!r}; registered: {list(_REGISTRY)}")
    return _REGISTRY[name]


def list_metrics() -> list[str]:
    return sorted(_REGISTRY)


# built-ins: registered lazily on first access to avoid heavy imports at startup
def _register_builtins() -> None:
    if "pesq" in _REGISTRY:
        return
    from .stoi_pesq import pesq_score, stoi_score
    from .mcd import mcd as mcd_fn
    from .speaker_sim import speaker_similarity
    _REGISTRY["pesq"] = pesq_score
    _REGISTRY["stoi"] = stoi_score
    _REGISTRY["mcd"] = mcd_fn
    _REGISTRY["speaker_sim"] = speaker_similarity


def resolve(name: str) -> MetricFn:
    _register_builtins()
    return get(name)
