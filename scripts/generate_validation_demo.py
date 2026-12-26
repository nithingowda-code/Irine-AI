"""Generate a small, reproducible synthetic segmentation dataset."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data" / "validation_demo"


def generate() -> None:
    rng = np.random.default_rng(42)
    for split, count in (("train", 4), ("val", 8)):
        images = ROOT / "images" / split
        labels = ROOT / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = np.full((320, 480, 3), (205, 210, 215), dtype=np.uint8)
            rows = []
            for center in (110, 350):
                x = center + int(rng.integers(-15, 16))
                y = int(rng.integers(125, 196))
                width, height = int(rng.integers(90, 130)), int(rng.integers(60, 95))
                angle = float(rng.uniform(-35, 35))
                points = np.rint(cv2.boxPoints(((x, y), (width, height), angle))).astype(np.int32)
                cv2.fillPoly(image, [points + (5, 7)], (155, 160, 165))
                color = tuple(int(v) for v in rng.integers(35, 145, size=3))
                cv2.fillPoly(image, [points], color)
                normalized = points / np.array([480, 320])
                rows.append("0 " + " ".join(f"{v:.6f}" for v in normalized.reshape(-1)))
            stem = f"{split}_{index:02d}"
            if not cv2.imwrite(str(images / f"{stem}.png"), image):
                raise OSError(f"Could not write {stem}")
            (labels / f"{stem}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (ROOT / "dataset.yaml").write_text(
        "train: images/train\nval: images/val\nnames:\n  0: object\n", encoding="utf-8"
    )


if __name__ == "__main__":
    generate()
