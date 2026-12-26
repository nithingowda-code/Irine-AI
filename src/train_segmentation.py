"""Train, validate, and publish an Ultralytics YOLO segmentation model."""

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import CUSTOM_MODEL_PATH, FALLBACK_MODEL_NAME


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse training hyperparameters and dataset configuration."""
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate a YOLO instance segmentation model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data" / "dataset.yaml",
        help="Ultralytics dataset YAML (default: data/dataset.yaml).",
    )
    parser.add_argument(
        "--model",
        default=FALLBACK_MODEL_NAME,
        help="Segmentation checkpoint or Ultralytics model name.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    return parser.parse_args(argv)


def _load_dataset_config(data_path: Path) -> dict[str, Any]:
    """Load dataset YAML and resolve split image paths."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset YAML does not exist: {data_path}")
    with data_path.open("r", encoding="utf-8") as yaml_file:
        config = yaml.safe_load(yaml_file)
    if not isinstance(config, dict):
        raise ValueError("Dataset YAML must contain a mapping.")

    root = Path(config.get("path", data_path.parent))
    if not root.is_absolute():
        root = (data_path.parent / root).resolve()
    config["_resolved_splits"] = {}
    for split in ("train", "val", "test"):
        value = config.get(split)
        if value is None:
            config["_resolved_splits"][split] = None
            continue
        paths = value if isinstance(value, list) else [value]
        resolved = [
            Path(path) if Path(path).is_absolute() else root / Path(path)
            for path in paths
        ]
        config["_resolved_splits"][split] = resolved
    if not config.get("train") or not config.get("val"):
        raise ValueError("Dataset YAML must define both 'train' and 'val' splits.")
    return config


def _split_has_images(paths: list[Path] | None) -> bool:
    """Return whether a split resolves to an image directory/file with images."""
    if not paths:
        return False
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    for path in paths:
        if path.is_file() and path.suffix.lower() in image_suffixes:
            return True
        if path.is_dir() and any(
            image.is_file() and image.suffix.lower() in image_suffixes
            for image in path.rglob("*")
        ):
            return True
    return False


def _segmentation_metrics(results: Any) -> dict[str, float]:
    """Extract mask metrics, including aggregate F1, from YOLO results."""
    from src.segmentation_metrics import mask_metrics

    return mask_metrics(results)


def _find_best_checkpoint(train_results: Any, model: Any) -> Path:
    """Resolve the trainer's best checkpoint after training."""
    candidates: list[Path] = []
    save_dir = getattr(train_results, "save_dir", None)
    if save_dir is None:
        trainer = getattr(model, "trainer", None)
        save_dir = getattr(trainer, "save_dir", None)
    if save_dir is not None:
        candidates.append(Path(save_dir) / "weights" / "best.pt")

    trainer_best = getattr(getattr(model, "trainer", None), "best", None)
    if trainer_best:
        candidates.append(Path(trainer_best))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Ultralytics training completed without a best.pt checkpoint."
    )


def _print_metrics(split: str, metrics: dict[str, float]) -> None:
    """Print one concise segmentation metric summary."""
    print(
        f"{split} mask metrics: "
        f"Precision={metrics['precision']:.4f}, "
        f"Recall={metrics['recall']:.4f}, "
        f"F1={metrics['f1']:.4f}, "
        f"mAP50={metrics['mAP50']:.4f}, "
        f"mAP50-95={metrics['mAP50-95']:.4f}"
    )


def train_and_evaluate(args: argparse.Namespace) -> Path:
    """Train a YOLO segmentation model and publish its best checkpoint."""
    if min(args.epochs, args.imgsz, args.batch) <= 0:
        raise ValueError("epochs, imgsz, and batch must all be positive.")
    data_path = Path(args.data).resolve()
    dataset_config = _load_dataset_config(data_path)

    from ultralytics import YOLO

    model = YOLO(args.model)
    train_results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        task="segment",
    )
    best_checkpoint = _find_best_checkpoint(train_results, model)
    CUSTOM_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint, CUSTOM_MODEL_PATH)
    print(f"Best checkpoint copied to {CUSTOM_MODEL_PATH}")

    evaluation_model = YOLO(str(CUSTOM_MODEL_PATH))
    for split in ("val", "test"):
        split_paths = dataset_config["_resolved_splits"].get(split)
        if not split_paths:
            print(f"Skipping {split} evaluation: split is not configured.")
            continue
        if not _split_has_images(split_paths):
            if split == "val":
                raise ValueError("Validation split contains no images.")
            print("Skipping test evaluation: test split contains no images.")
            continue
        results = evaluation_model.val(
            data=str(data_path),
            split=split,
            imgsz=args.imgsz,
            task="segment",
        )
        _print_metrics(split, _segmentation_metrics(results))
    return CUSTOM_MODEL_PATH


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    args = _parse_args(argv)
    checkpoint = train_and_evaluate(args)
    print(f"Training and evaluation complete: {checkpoint}")


if __name__ == "__main__":
    main()
