import pytest

from arena.metrics.registry import get, list_metrics, register


def test_register_and_get():
    @register("_test_noop")
    def _noop(ref, deg, sr):
        return 0.0
    assert "_test_noop" in list_metrics()
    assert get("_test_noop")(None, None, 16000) == 0.0


def test_register_rejects_duplicate():
    @register("_dup_metric")
    def _a(ref, deg, sr):
        return 1.0
    with pytest.raises(ValueError):
        @register("_dup_metric")
        def _b(ref, deg, sr):
            return 2.0


def test_get_raises_on_unknown():
    with pytest.raises(KeyError):
        get("does-not-exist-xyz")
