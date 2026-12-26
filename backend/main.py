"""FastAPI endpoints for 2D measurement, live tracking, and inspection history."""

from contextlib import asynccontextmanager
import logging
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from backend import database
from backend.exports import build_csv, build_pdf
from src.demo_evaluation import evaluate_demo
from src.packaging import process_packaging_chat
from src.preprocessing import capture_background
from backend.schemas import (
    HealthResponse,
    InspectionHistoryRecord,
    InspectionHistorySaveRequest,
    MeasurementFormConfig,
    MeasurementResponse,
    PackagingChatRequest,
    PackagingChatResponse,
    SessionExportRequest,
)
from config.settings import CUSTOM_MODEL_PATH, FALLBACK_MODEL_NAME, PROJECT_ROOT
from src.pipeline import (
    reset_live_tracker_state,
    run_live_frame,
    run_measurement_pipeline,
    run_sample_measurement_pipeline,
)

MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_FRAME_BYTES = 10 * 1024 * 1024
LIVE_FRAME_MAGIC = b"IRNE"
LIVE_FRAME_HEADER_BYTES = 12


def _unpack_live_frame_packet(packet: bytes) -> tuple[int | None, bytes]:
    """Extract an optional monotonic frame ID from a versioned binary packet."""
    if not packet.startswith(LIVE_FRAME_MAGIC):
        return None, packet
    if len(packet) < LIVE_FRAME_HEADER_BYTES:
        raise ValueError("Malformed live-frame packet header.")
    frame_id = int.from_bytes(packet[4:LIVE_FRAME_HEADER_BYTES], "big")
    return frame_id, packet[LIVE_FRAME_HEADER_BYTES:]


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize local persistence once when the API starts."""
    database.initialize_database()
    yield


app = FastAPI(
    title="Irine AI Measurement API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/api/evaluation/demo")
def evaluate_validation_demo() -> dict:
    """Evaluate the bundled checkpoint on the labeled synthetic dataset."""
    try:
        return evaluate_demo()
    except Exception as error:
        logging.getLogger(__name__).exception("Synthetic validation failed")
        raise HTTPException(status_code=503, detail="Validation failed. Check the backend logs and bundled checkpoint.") from error


def _model_readiness() -> tuple[str, bool]:
    """Report the default pretrained model and whether local weights exist."""
    model_path = Path(FALLBACK_MODEL_NAME)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    return FALLBACK_MODEL_NAME, model_path.is_file() or CUSTOM_MODEL_PATH.is_file()


def _build_config(
    calibration_mode: str,
    manual_ppm: float,
    marker_size_mm: float,
    unit: str,
    conf_threshold: float,
    denoise_method: str,
    nominal_length: float,
    nominal_width: float,
    length_neg_tol: float,
    length_pos_tol: float,
    width_neg_tol: float,
    width_pos_tol: float,
    calibration_multiplier: float = 1.0,
    object_height_mm: float = 0.0,
    camera_distance_mm: float = 400.0,
    model_choice: str = "pretrained",
    background_filter_mode: str = "off",
    include_previews: bool = False,
    packaging_clearance_mm: float = 10.0,
) -> tuple[MeasurementFormConfig, dict[str, float], dict[str, Any]]:
    """Validate form values and produce pipeline-ready dimensions/tolerances."""
    try:
        config = MeasurementFormConfig(
            model_choice=model_choice,
            calibration_mode=calibration_mode,
            manual_ppm=manual_ppm,
            calibration_multiplier=calibration_multiplier,
            object_height_mm=object_height_mm,
            camera_distance_mm=camera_distance_mm,
            marker_size_mm=marker_size_mm,
            unit=unit,
            conf_threshold=conf_threshold,
            denoise_method=denoise_method,
            background_filter_mode=background_filter_mode,
            include_previews=include_previews,
            packaging_clearance_mm=packaging_clearance_mm,
            nominal_length=nominal_length,
            nominal_width=nominal_width,
            length_neg_tol=length_neg_tol,
            length_pos_tol=length_pos_tol,
            width_neg_tol=width_neg_tol,
            width_pos_tol=width_pos_tol,
        )
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=error.errors()) from error

    nominal = {"length": config.nominal_length, "width": config.nominal_width}
    tolerances: dict[str, Any] = {
        "length": {
            "neg_tol": config.length_neg_tol,
            "pos_tol": config.length_pos_tol,
        },
        "width": {
            "neg_tol": config.width_neg_tol,
            "pos_tol": config.width_pos_tol,
        },
    }
    return config, nominal, tolerances


def _run_pipeline(
    image_bytes: bytes,
    config: MeasurementFormConfig,
    nominal: dict[str, float],
    tolerances: dict[str, Any],
) -> dict[str, Any]:
    """Run the service and translate user-correctable processing errors."""
    try:
        return run_measurement_pipeline(
            image_bytes,
            model_choice=config.model_choice,
            calibration_mode=config.calibration_mode,
            manual_ppm=config.manual_ppm,
            calibration_multiplier=config.calibration_multiplier,
            object_height_mm=config.object_height_mm,
            camera_distance_mm=config.camera_distance_mm,
            marker_size_mm=config.marker_size_mm,
            unit=config.unit,
            conf_threshold=config.conf_threshold,
            denoise_method=config.denoise_method,
            background_filter_mode=config.background_filter_mode,
            include_previews=config.include_previews,
            packaging_clearance_mm=config.packaging_clearance_mm,
            nominal=nominal,
            tolerances=tolerances,
        )
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _live_parameters(
    query: Any,
) -> tuple[MeasurementFormConfig, dict[str, float], dict[str, Any]]:
    """Validate live WebSocket query settings and build tolerance mappings."""
    config_fields = set(MeasurementFormConfig.model_fields)
    values = {key: value for key, value in query.items() if key in config_fields}
    try:
        config = MeasurementFormConfig.model_validate(values)
    except ValidationError as error:
        raise ValueError(str(error)) from error
    nominal = {"length": config.nominal_length, "width": config.nominal_width}
    tolerances: dict[str, Any] = {
        "length": {
            "neg_tol": config.length_neg_tol,
            "pos_tol": config.length_pos_tol,
        },
        "width": {
            "neg_tol": config.width_neg_tol,
            "pos_tol": config.width_pos_tol,
        },
    }
    return config, nominal, tolerances


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report API health and local segmentation-weight availability."""
    model_source, model_ready = _model_readiness()
    return HealthResponse(
        api_ready=True,
        model_ready=model_ready,
        model_source=model_source,
        detail=(
            "Segmentation weights are available locally."
            if model_ready
            else "Segmentation weights will be downloaded on the first inference request."
        ),
    )


@app.post("/api/background-reference")
async def set_background_reference(image: Annotated[UploadFile, File(...)]) -> dict[str, bool]:
    """Store the user's captured bare-desk frame for desk subtraction."""
    image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
    if not image_bytes or len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Background image must be non-empty and at most 25 MB.")
    frame = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="Unable to decode bare-desk reference image.")
    try:
        capture_background(frame)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {"ready": True}


@app.post("/api/measure", response_model=MeasurementResponse)
async def measure(
    image: Annotated[UploadFile, File(...)],
    model_choice: Annotated[str, Form()] = "pretrained",
    calibration_mode: Annotated[str, Form()] = "aruco",
    manual_ppm: Annotated[float, Form()] = 5.0,
    marker_size_mm: Annotated[float, Form()] = 50.0,
    unit: Annotated[str, Form()] = "mm",
    conf_threshold: Annotated[float, Form()] = 0.15,
    denoise_method: Annotated[str, Form()] = "bilateral",
    nominal_length: Annotated[float, Form()] = 100.0,
    nominal_width: Annotated[float, Form()] = 50.0,
    length_neg_tol: Annotated[float, Form()] = 2.0,
    length_pos_tol: Annotated[float, Form()] = 2.0,
    width_neg_tol: Annotated[float, Form()] = 2.0,
    width_pos_tol: Annotated[float, Form()] = 2.0,
    calibration_multiplier: Annotated[float, Form()] = 1.0,
    object_height_mm: Annotated[float, Form(ge=0)] = 0.0,
    camera_distance_mm: Annotated[float, Form(gt=0)] = 400.0,
    background_filter_mode: Annotated[str, Form()] = "off",
    include_previews: Annotated[bool, Form()] = False,
    packaging_clearance_mm: Annotated[float, Form(ge=0, le=200)] = 10.0,
) -> dict[str, Any]:
    """Measure an uploaded image using multipart form controls."""
    image_bytes = await image.read(MAX_IMAGE_BYTES + 1)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds 25 MB.")
    config, nominal, tolerances = _build_config(
        calibration_mode,
        manual_ppm,
        marker_size_mm,
        unit,
        conf_threshold,
        denoise_method,
        nominal_length,
        nominal_width,
        length_neg_tol,
        length_pos_tol,
        width_neg_tol,
        width_pos_tol,
        calibration_multiplier,
        object_height_mm,
        camera_distance_mm,
        model_choice,
        background_filter_mode,
        include_previews,
        packaging_clearance_mm,
    )
    return _run_pipeline(image_bytes, config, nominal, tolerances)


@app.websocket("/ws/live")
async def live(websocket: WebSocket) -> None:
    """Receive webcam JPEG frames and return tracked 2D dimensions."""
    try:
        config, nominal, tolerances = _live_parameters(websocket.query_params)
    except ValueError as error:
        await websocket.close(code=1008, reason=str(error)[:120])
        return

    await websocket.accept()
    reset_live_tracker_state()
    try:
        while True:
            packet = await websocket.receive_bytes()
            try:
                frame_id, frame_bytes = _unpack_live_frame_packet(packet)
            except ValueError as error:
                await websocket.send_json({"error": str(error)})
                continue
            if not frame_bytes or len(frame_bytes) > MAX_FRAME_BYTES:
                await websocket.send_json(
                    {
                        "error": "Live frame must be non-empty and at most 10 MB.",
                        "frame_id": frame_id,
                    }
                )
                continue
            frame = cv2.imdecode(
                np.frombuffer(frame_bytes, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if frame is None:
                await websocket.send_json(
                    {"error": "Unable to decode live frame.", "frame_id": frame_id}
                )
                continue
            height, width = frame.shape[:2]
            if width > 640:
                resized_height = max(1, round(height * 640 / width))
                frame = cv2.resize(
                    frame,
                    (640, resized_height),
                    interpolation=cv2.INTER_AREA,
                )
            try:
                result = await run_in_threadpool(
                    run_live_frame,
                    frame,
                    model_choice=config.model_choice,
                    estimate_distance=config.estimate_distance,
                    calibration_mode=config.calibration_mode,
                    manual_ppm=config.manual_ppm,
                    calibration_multiplier=config.calibration_multiplier,
                    object_height_mm=config.object_height_mm,
                    camera_distance_mm=config.camera_distance_mm,
                    marker_size_mm=config.marker_size_mm,
                    unit=config.unit,
                    conf_threshold=config.conf_threshold,
                    denoise_method=config.denoise_method,
                    background_filter_mode=config.background_filter_mode,
                    include_previews=config.include_previews,
                    packaging_clearance_mm=config.packaging_clearance_mm,
                    nominal=nominal,
                    tolerances=tolerances,
                )
            except (ValueError, FileNotFoundError, RuntimeError) as error:
                await websocket.send_json(
                    {"error": str(error), "frame_id": frame_id}
                )
                break
            result["frame_id"] = frame_id
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return


@app.get("/api/sample", response_model=MeasurementResponse)
def sample(
    model_choice: str = Query(default="pretrained"),
    calibration_mode: str = Query(default="aruco"),
    manual_ppm: float = Query(default=5.0),
    marker_size_mm: float = Query(default=50.0),
    unit: str = Query(default="mm"),
    conf_threshold: float = Query(default=0.15),
    denoise_method: str = Query(default="bilateral"),
    nominal_length: float = Query(default=100.0),
    nominal_width: float = Query(default=50.0),
    length_neg_tol: float = Query(default=2.0),
    length_pos_tol: float = Query(default=2.0),
    width_neg_tol: float = Query(default=2.0),
    width_pos_tol: float = Query(default=2.0),
    calibration_multiplier: float = Query(default=1.0),
    object_height_mm: float = Query(default=0.0, ge=0),
    camera_distance_mm: float = Query(default=400.0, gt=0),
    background_filter_mode: str = Query(default="off"),
    include_previews: bool = Query(default=False),
    packaging_clearance_mm: float = Query(default=10.0, ge=0, le=200),
) -> dict[str, Any]:
    """Generate and measure the built-in marker-and-rectangle demo."""
    config, nominal, tolerances = _build_config(
        calibration_mode,
        manual_ppm,
        marker_size_mm,
        unit,
        conf_threshold,
        denoise_method,
        nominal_length,
        nominal_width,
        length_neg_tol,
        length_pos_tol,
        width_neg_tol,
        width_pos_tol,
        calibration_multiplier,
        object_height_mm,
        camera_distance_mm,
        model_choice,
        background_filter_mode,
        include_previews,
        packaging_clearance_mm,
    )
    try:
        return run_sample_measurement_pipeline(
            model_choice=config.model_choice,
            calibration_mode=config.calibration_mode,
            manual_ppm=config.manual_ppm,
            calibration_multiplier=config.calibration_multiplier,
            object_height_mm=config.object_height_mm,
            camera_distance_mm=config.camera_distance_mm,
            marker_size_mm=config.marker_size_mm,
            unit=config.unit,
            conf_threshold=config.conf_threshold,
            denoise_method=config.denoise_method,
            background_filter_mode=config.background_filter_mode,
            include_previews=config.include_previews,
            packaging_clearance_mm=config.packaging_clearance_mm,
            nominal=nominal,
            tolerances=tolerances,
        )
    except (ValueError, RuntimeError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/api/history", response_model=list[InspectionHistoryRecord])
def get_history(
    limit: Annotated[int, Query(ge=1, le=1000)] = 500,
) -> list[dict[str, Any]]:
    """Return recently persisted inspections."""
    return database.list_inspections(limit)


@app.post(
    "/api/history",
    response_model=list[InspectionHistoryRecord],
    status_code=201,
)
def save_history(
    request: InspectionHistorySaveRequest,
) -> list[dict[str, Any]]:
    """Persist one or more completed object inspection records."""
    return [
        database.save_inspection(record.model_dump())
        for record in request.records
    ]


@app.post("/api/export/csv")
def export_csv(request: SessionExportRequest) -> Response:
    return Response(build_csv(request.records), media_type="text/csv; charset=utf-8", headers={"Content-Disposition": "attachment; filename=irine-ai-session.csv"})


@app.post("/api/export/pdf")
def export_pdf(request: SessionExportRequest) -> Response:
    try:
        content = build_pdf(request.records)
    except ImportError as error:
        raise HTTPException(status_code=503, detail="Install fpdf2 for PDF export.") from error
    return Response(content, media_type="application/pdf", headers={"Content-Disposition": "attachment; filename=irine-ai-session.pdf"})


@app.post("/api/packaging/chat", response_model=PackagingChatResponse)
def packaging_chat(request: PackagingChatRequest) -> dict[str, Any]:
    """Process initial Smart Packaging recommendations and interactive user follow-ups."""
    try:
        return process_packaging_chat(
            class_name=request.class_name,
            length=request.length,
            breadth=request.breadth,
            unit=request.unit,
            base_clearance_mm=request.base_clearance_mm,
            message=request.message,
            material_choice=request.material_choice,
            current_material=request.current_material,
            shape_profile=request.shape_profile,
            solidity=request.solidity,
            circularity=request.circularity,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
