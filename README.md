# Irine AI — Precision Computer Vision Metrology

Pipeline: Preprocessing -> ArUco/Manual Calibration -> YOLO26 Segmentation
-> Contour & minAreaRect -> 2D mm/cm Conversion -> Tolerance Check -> Dashboard

## macOS setup

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Prototype workflow

The dashboard accepts uploaded JPG/PNG/WEBP images or webcam input. The React
dashboard streams live webcam frames to a persistent tracker and renders the
dimension HUD directly on a canvas; Streamlit's **Live Real-Time Mode** uses
WebRTC for continuous video. Use **Generate & Run Sample Test Object** to
inspect a synthetic 50 mm ArUco marker and rotated rectangle without an
external image. Annotated still-image results can be saved to
`outputs/segmented_images/`; completed inspections are kept in the session
history and can be downloaded as CSV.

ArUco support is provided by `opencv-contrib-python`. For benchmark evaluation,
`src/dataset_utils.py` creates the ground-truth CSV template and evaluates
measurement results against labeled image rows.

## Dataset & Model Training Guide

### 1. Generate and print a calibration marker

Generate a `DICT_4X4_50` marker PNG, then print it at a measured 50 mm square
(disable “fit to page” scaling). Include it in the same plane as each object
during image capture.

```bash
python -c "from pathlib import Path; from src.prepare_yolo_dataset import generate_aruco_marker_png; generate_aruco_marker_png(Path('outputs/aruco_marker.png'), marker_id=0)"
```

### 2. Convert annotations and prepare splits

Export polygon annotations from MVTec D2S, COCO Instance Segmentation, or
Roboflow/CVAT as COCO JSON. Convert them to Ultralytics YOLO-Seg images and
labels:

```python
from pathlib import Path
from src.prepare_yolo_dataset import convert_coco_to_yolo_seg

convert_coco_to_yolo_seg(
    Path("data/source/instances.json"),
    Path("data/source/images"),
    Path("data/converted"),
)
```

To create train/validation/test splits, prepare a metadata CSV with
`object_id`, `object_class`, `image_path`, and `annotation_path` columns. Paths
may be absolute or relative to the CSV; annotations must be YOLO-Seg polygon
`.txt` files. Grouping by `object_id` (and keeping shared source images
together) prevents images of the same physical object from leaking across
splits.

```python
from pathlib import Path
from src.prepare_yolo_dataset import split_dataset_by_object

split_dataset_by_object(
    Path("data/metadata.csv"),
    Path("data/dataset.yaml"),
)
```

The generated dataset uses `train/images`, `train/labels`,
`validation/images`, `validation/labels`, and `test/images`, `test/labels`.
COCO conversion writes contiguous class IDs in category-ID order; metadata
splitting rewrites labels to the sorted `object_class` mapping it places in
`dataset.yaml`. MVTec D2S (21,000 images / 60 product classes) and COCO are
segmentation benchmarks; VGM's 221 RGB images with planar dimension and camera
distance labels are intended for physical measurement validation.

### 3. Train and evaluate YOLO segmentation

Install dependencies from `requirements.txt`, prepare `data/dataset.yaml`, and
run:

```bash
python src/train_segmentation.py \
  --data data/dataset.yaml \
  --model yolo26n-seg.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 16
```

The script fine-tunes the segmentation model, logs mask Precision, Recall,
mAP50, and mAP50-95 on configured validation and test splits, and copies
Ultralytics' best checkpoint to `models/segmentation/best.pt`. This is an
offline training artifact. Runtime defaults to pretrained `yolo26n-seg.pt` for
COCO class names. The UI also offers the custom `best.pt`; if that model
detects nothing, inference falls back to pretrained YOLO before OpenCV.

### 4. Evaluate physical dimension error

Create a ground-truth CSV using `create_ground_truth_template`, fill in image
paths and actual dimensions in millimeters, and evaluate with the calibrated
pixels-per-millimeter scale:

```bash
python -c "from pathlib import Path; from src.dataset_utils import evaluate_dataset_csv; print(evaluate_dataset_csv(Path('data/ground_truth.csv'), pixels_per_mm=5.0))"
```

The report includes overall mean absolute error, mean percentage error, and
the percentage of measured dimensions within the project's default ±2 mm
tolerance. Use VGM or custom captured-object ground truth for physical
measurement validation; segmentation labels alone do not provide real-world
dimensions.

## Decoupled API and React dashboard

The reusable workflow in `src/pipeline.py` powers both the REST API and the
Streamlit fallback. Inspection history is stored locally in
`outputs/inspections.db`.

The FastAPI backend uses the existing project `venv/`. To enable local metric
depth estimation without changing that environment, set up the optional
runtime and start the backend with:

```bash
python3 scripts/setup_depth_runtime.py
./.depth-runtime/bin/python scripts/run_depth_backend.py backend.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal, install and start the Vite frontend:

```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:5173](http://localhost:5173). Vite proxies `/api`
requests and `/ws/live` frames to the backend on port 8000. The API allows
both localhost frontend origins. The first inference may download the
pretrained YOLO weights.
The original Streamlit interface remains available with
`streamlit run app.py`.

The application defaults to pretrained `yolo26n-seg.pt` and a confidence of
0.15. Select `best.pt` in the UI to use custom weights; an empty custom-model
frame falls back to pretrained YOLO, then to OpenCV contours. The optional
offline training utilities remain available for dataset preparation and
benchmarking.

### Experimental live distance estimates

The React live view can estimate the visible surface depth of each detected
object with the local [Depth Anything V2 Metric Indoor Small model](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf).
The model is downloaded from Hugging Face on first use and inference runs on
the machine (webcam frames are not sent to a depth service). Estimates are
experimental and should be checked against a tape measure; they are not
precision metrology. The Samsung Galaxy S23 is detected as a generic cell
phone, so the detector cannot verify the phone model. When the detected phone
is a bare, face-up Galaxy S23, the pipeline can use its published 146.3 ×
70.9 mm body dimensions as a planar reference for objects on the same surface.
Do not use this fallback with another phone, a case, or objects at a different
height; use an ArUco marker or manual calibration instead. This planar scale
does not determine camera-to-object distance.

To keep the existing `venv/` untouched, create an optional runtime that reuses
its installed project packages and installs only the depth-model dependency:

```bash
python3 scripts/setup_depth_runtime.py
./.depth-runtime/bin/python scripts/run_depth_backend.py backend.main:app --reload --host 127.0.0.1 --port 8000
```

Set up the optional runtime before enabling **Estimate object distance** in the
React sidebar; the option is off by default so missing depth dependencies do
not interrupt dimension measurements. The first detected object may take
longer while the model weights are downloaded; later frames reuse a recent
depth map to limit inference overhead. A depth-model error is reported in the
live status without stopping segmentation or calibrated dimensions.

Live mode caches an ArUco-derived pixels-per-millimeter scale for matching
frame dimensions while the marker is temporarily occluded. The React camera
sends one resized frame at a time to avoid building an inference backlog; the
browser redraws the latest segmentation polygons, tracked boxes, and dimension
pills at display refresh rate. Per-track length and width use an exponential
moving average to reduce frame-to-frame jitter. Actual inference latency
depends on available hardware.


### Segmentation precision, recall and F1

The React dashboard includes **Model validation metrics**. Select **Evaluate sample dataset**
to run `best.pt` on the eight labeled synthetic validation images in
`data/validation_demo`. The first evaluation may take a minute on CPU. Scores
are mask metrics from Ultralytics validation and do not establish real-world
accuracy. The dataset includes a separate four-image training split and can be
regenerated with `python scripts/generate_validation_demo.py`.

Training validation prints mask precision, recall, F1, mAP50 and mAP50-95.
To evaluate an existing segmentation checkpoint on a labeled Ultralytics dataset:

    python -m src.segmentation_metrics --model models/segmentation/best.pt --data data/dataset.yaml --split val --output outputs/mask_metrics.json

Use --split test when the dataset YAML defines a test split. The optional JSON
report contains scores on a 0–1 scale. F1 is the harmonic mean of the aggregate
mask precision and recall returned by Ultralytics. It is not a per-class average
of F1 scores. Metrics require labeled segmentation masks and are not computed
from an unlabeled webcam frame.
