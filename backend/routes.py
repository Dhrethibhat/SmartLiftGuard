"""FastAPI API routes for SmartLiftGuard."""

import csv
import io
import os

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from access_service import process_access
from camera_service import generate_camera_frames, get_live_status, stop_camera
from config import OUTPUT_DIR
from database import get_all_detections, get_summary_from_db
from detection import get_model_status
from video_service import process_uploaded_video, save_uploaded_video

router = APIRouter()


@router.get("/detections")
def get_detections() -> dict:
    """Return logged detection events from the database."""
    return {"detections": get_all_detections()}


@router.get("/summary")
def get_summary() -> dict:
    """Return DB-backed totals plus live inference latency/FPS."""
    summary = get_summary_from_db()
    live = get_live_status()
    summary["avg_latency_ms"] = live.get("avg_latency_ms", 0.0)
    summary["fps"] = live.get("fps", 0.0)
    summary["model_status"] = get_model_status()
    return summary


@router.get("/events/csv")
def download_events_csv() -> StreamingResponse:
    """Download all detection events as a CSV file."""
    records = get_all_detections()
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "id",
        "timestamp",
        "category",
        "confidence",
        "source",
        "exempt",
        "access_decision",
        "siren_status",
    ])
    for row in records:
        writer.writerow([
            row["id"],
            row["timestamp"],
            row["category"],
            row["confidence"] if row["confidence"] is not None else "",
            row["source"],
            row["exempt"],
            row["access_decision"],
            row["siren_status"],
        ])

    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=smartlift_events.csv"},
    )


class AccessRequest(BaseModel):
    """Manual access-check payload for ID-based mode."""

    lecturer_detected: bool = False
    badge_detected: bool = False
    student_detected: bool = False
    no_id_detected: bool = False
    wheelchair_detected: bool = False
    confidence: float = 1.0


@router.post("/check-access")
def check_person_access(request: AccessRequest) -> dict:
    """Evaluate and log a manual ID/wheelchair access check."""
    return process_access(
        lecturer_detected=request.lecturer_detected,
        badge_detected=request.badge_detected,
        student_detected=request.student_detected,
        no_id_detected=request.no_id_detected,
        wheelchair_detected=request.wheelchair_detected,
        confidence=request.confidence,
        source="api",
    )


@router.post("/upload-video")
async def upload_video(file: UploadFile = File(...)) -> dict:
    """Save an uploaded video for processing."""
    return save_uploaded_video(file)


@router.post("/process-video/{filename}")
def process_video(filename: str) -> dict:
    """Run ID-based detection + wheelchair exemption on an uploaded video."""
    try:
        return process_uploaded_video(filename)
    except (ValueError, FileNotFoundError) as error:
        raise HTTPException(status_code=400, detail=str(error))
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error))


@router.get("/processed-video/{filename}")
def get_processed_video(filename: str) -> FileResponse:
    """Serve a processed MP4 video."""
    safe_name = os.path.basename(filename)
    file_path = os.path.join(OUTPUT_DIR, safe_name)

    if not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Processed video not found.")

    return FileResponse(file_path, media_type="video/mp4", filename=safe_name)


@router.get("/live-camera")
def live_camera() -> StreamingResponse:
    """Stream live webcam MJPEG frames with detection overlays."""
    return StreamingResponse(
        generate_camera_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.post("/stop-camera")
def stop_live_camera() -> dict:
    """Stop the active live webcam stream."""
    stop_camera()
    return {"message": "Camera stopped successfully"}


@router.get("/live-status")
def live_camera_status() -> dict:
    """Return current live monitoring state, latency, FPS, and model health."""
    status = dict(get_live_status())
    status["model_status"] = get_model_status()
    return status
