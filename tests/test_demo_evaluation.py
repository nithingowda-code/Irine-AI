import cv2
import pytest
import yaml
from fastapi.testclient import TestClient

from backend import main
from src.demo_evaluation import DATASET


def test_demo_dataset_has_valid_polygon_labels():
    config = yaml.safe_load(DATASET.read_text(encoding="utf-8"))
    assert config["names"] == {0: "object"}
    for split in ("train", "val"):
        images = list((DATASET.parent / "images" / split).glob("*.png"))
        assert images
        for image in images:
            assert cv2.imread(str(image)) is not None
            rows = (DATASET.parent / "labels" / split / f"{image.stem}.txt").read_text().splitlines()
            assert rows
            for row in rows:
                fields = row.split()
                assert fields[0] == "0" and len(fields) >= 7 and len(fields) % 2 == 1
                assert all(0 <= float(value) <= 1 for value in fields[1:])


def test_demo_endpoint_returns_report(monkeypatch):
    report = {"metrics": {"precision": 0.8, "recall": 0.6, "f1": 0.6857},
              "dataset": "Synthetic validation demo", "image_count": 8, "model": "best.pt"}
    monkeypatch.setattr(main, "evaluate_demo", lambda: report)
    with TestClient(main.app) as client:
        response = client.post("/api/evaluation/demo")
    assert response.status_code == 200
    assert response.json() == report


def test_demo_endpoint_reports_failure(monkeypatch):
    def fail():
        raise FileNotFoundError("missing checkpoint")

    monkeypatch.setattr(main, "evaluate_demo", fail)
    with TestClient(main.app) as client:
        assert client.post("/api/evaluation/demo").status_code == 503
