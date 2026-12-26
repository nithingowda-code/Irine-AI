"""Evaluate the bundled checkpoint on the synthetic validation dataset."""

from threading import Lock

from config.settings import CUSTOM_MODEL_PATH, PROJECT_ROOT
from src.segmentation_metrics import mask_metrics

DATASET = PROJECT_ROOT / "data" / "validation_demo" / "dataset.yaml"
_LOCK = Lock()


def evaluate_demo() -> dict:
    """Run mask validation against the bundled labeled images."""
    if not DATASET.is_file() or not CUSTOM_MODEL_PATH.is_file():
        raise FileNotFoundError("The demo dataset or bundled best.pt checkpoint is missing.")
    from ultralytics import YOLO

    with _LOCK:
        model = YOLO(str(CUSTOM_MODEL_PATH))
        results = model.val(
            data=str(DATASET), split="val", task="segment", imgsz=320,
            batch=4, workers=0, device="cpu", plots=False, verbose=False,
            project=str(PROJECT_ROOT / "outputs" / "evaluation"), name="demo", exist_ok=True,
        )
    return {
        "metrics": mask_metrics(results),
        "dataset": "Synthetic validation demo",
        "image_count": len(list((DATASET.parent / "images" / "val").glob("*.png"))),
        "model": CUSTOM_MODEL_PATH.name,
    }
