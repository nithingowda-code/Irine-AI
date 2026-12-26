from types import SimpleNamespace

import pytest

from src.segmentation_metrics import mask_metrics
from src.train_segmentation import _segmentation_metrics


@pytest.mark.parametrize("precision,recall,expected", [(0.8, 0.6, 0.6857142857), (0, 0, 0), (1, 1, 1), (0, 1, 0)])
def test_mask_f1(precision, recall, expected):
    results = SimpleNamespace(seg=SimpleNamespace(mp=precision, mr=recall, map50=0.7, map=0.5))
    assert mask_metrics(results)["f1"] == pytest.approx(expected)
    assert _segmentation_metrics(results) == mask_metrics(results)


def test_results_dict_fallback():
    results = SimpleNamespace(results_dict={"metrics/precision(M)": 0.5, "metrics/recall(M)": 1.0,
                                            "metrics/mAP50(M)": 0.6, "metrics/mAP50-95(M)": 0.4})
    assert mask_metrics(results)["f1"] == pytest.approx(2 / 3)


def test_missing_metrics_raise():
    with pytest.raises(RuntimeError):
        mask_metrics(SimpleNamespace())
