"""Summarize Ultralytics mask validation metrics."""

import argparse
import json
from pathlib import Path
from typing import Any


def mask_metrics(results: Any) -> dict[str, float]:
    """Return aggregate mask metrics and the harmonic mean of precision and recall."""
    metric = getattr(results, "seg", None)
    values = {
        "precision": getattr(metric, "mp", None),
        "recall": getattr(metric, "mr", None),
        "mAP50": getattr(metric, "map50", None),
        "mAP50-95": getattr(metric, "map", None),
    }
    fallback = getattr(results, "results_dict", {})
    keys = {"precision": "metrics/precision(M)", "recall": "metrics/recall(M)",
            "mAP50": "metrics/mAP50(M)", "mAP50-95": "metrics/mAP50-95(M)"}
    for name, key in keys.items():
        if values[name] is None and isinstance(fallback, dict):
            values[name] = fallback.get(key)
    if any(value is None for value in values.values()):
        raise RuntimeError("Ultralytics did not return all mask validation metrics.")
    scores = {name: float(value) for name, value in values.items()}
    precision, recall = scores["precision"], scores["recall"]
    scores["f1"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a segmentation model on labeled data.")
    parser.add_argument("--model", required=True, help="Segmentation checkpoint path")
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    from ultralytics import YOLO

    results = YOLO(args.model).val(data=args.data, split=args.split, task="segment")
    report = {"split": args.split, "mask_metrics": mask_metrics(results)}
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
