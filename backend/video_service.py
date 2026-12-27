"""Recorded video upload and frame-by-frame ID + wheelchair processing."""

import math
import os
import shutil
import subprocess
import time
import uuid
from typing import Any, Optional

import cv2
from fastapi import HTTPException, UploadFile

from access_service import StateSmoother
from config import MODEL_CONFIG, OUTPUT_DIR, UPLOAD_DIR
from decision import BANNER_OPEN, STATE_ALLOWED
from detection import detect_frame, draw_detection_overlays


ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]


def find_ffmpeg() -> Optional[str]:
    """Return path to ffmpeg executable if installed, otherwise None."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    local_app_data = os.environ.get("LOCALAPPDATA", "")
    possible_path = os.path.join(
        local_app_data,
        "Microsoft",
        "WinGet",
        "Packages",
        "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe",
        "ffmpeg-9.1-full_build",
        "bin",
        "ffmpeg.exe",
    )
    if os.path.isfile(possible_path):
        return possible_path
    return None


def save_uploaded_video(file: UploadFile) -> dict[str, str]:
    """Validate and save an uploaded video to `UPLOAD_DIR`."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded video must have a filename.")

    extension = os.path.splitext(file.filename)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format.")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{extension}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {"message": "Video uploaded successfully!", "filename": filename}


def process_uploaded_video(filename: str) -> dict[str, Any]:
    """Process a recorded video using ID-based detection + wheelchair exemption."""
    safe_name = os.path.basename(filename)
    extension = os.path.splitext(safe_name)[1].lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported video format.")

    input_path = os.path.join(UPLOAD_DIR, safe_name)
    if not os.path.isfile(input_path):
        raise FileNotFoundError("Uploaded video not found.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    temp_path = os.path.join(OUTPUT_DIR, f"temp_{uuid.uuid4().hex}.avi")
    output_filename = f"processed_{uuid.uuid4().hex}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    frame_count = 0
    detection_count = 0
    alert_events = 0
    allowed_events = 0
    wheelchair_exemptions = 0
    latencies: list[float] = []
    start_t = time.perf_counter()

    video_clock = {"t": 0.0}
    smoother = StateSmoother(time_fn=lambda: video_clock["t"])
    skip_n = max(1, MODEL_CONFIG.inference_frame_skip)

    last_result: dict[str, Any] = {
        "lecturers": [],
        "badges": [],
        "students": [],
        "no_id_persons": [],
        "wheelchairs": [],
        "lecturer_count": 0,
        "badge_count": 0,
        "student_count": 0,
        "no_id_count": 0,
        "non_exempt_count": 0,
        "exempt_count": 0,
        "exempt_no_id_count": 0,
        "accompanied_count": 0,
        "has_authorized": False,
        "has_non_exempt_student": False,
        "student_checked": True,
        "latency_ms": 0.0,
    }
    last_smoothed: dict[str, Any] = {
        "state": STATE_ALLOWED,
        "siren_status": "NO SIREN",
        "banner": BANNER_OPEN,
    }
    inferred_index = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if writer is None:
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    temp_path,
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError("Unable to initialize video writer.")

            video_clock["t"] = frame_count / fps

            if frame_count % skip_n == 0:
                last_result = detect_frame(frame, frame_index=inferred_index)
                inferred_index += 1
                latencies.append(last_result["latency_ms"])
                detection_count += (
                    len(last_result["lecturers"])
                    + len(last_result["badges"])
                    + len(last_result["students"])
                    + len(last_result.get("no_id_persons", []))
                    + len(last_result["wheelchairs"])
                )

                last_smoothed = smoother.update(last_result, source="video")
                for ev in last_smoothed.get("logged_events", []):
                    if ev["access_decision"] == "NOT ALLOWED":
                        alert_events += 1
                    else:
                        allowed_events += 1
                        if ev["exempt"] == 1:
                            wheelchair_exemptions += 1

            draw_detection_overlays(
                frame,
                last_result,
                state=last_smoothed["state"],
                banner=last_smoothed["banner"],
            )
            writer.write(frame)
            frame_count += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        if os.path.isfile(temp_path):
            os.remove(temp_path)
        raise ValueError("No frames could be read.")

    ffmpeg_path = find_ffmpeg()
    try:
        if ffmpeg_path:
            cmd = [
                ffmpeg_path,
                "-y",
                "-i",
                temp_path,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                output_path,
            ]
            conv = subprocess.run(cmd, capture_output=True, text=True)
            if conv.returncode != 0:
                raise RuntimeError("FFmpeg conversion failed: " + conv.stderr[-1000:])
        else:
            fallback_cap = cv2.VideoCapture(temp_path)
            fallback_writer = cv2.VideoWriter(
                output_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            try:
                while True:
                    ok, f = fallback_cap.read()
                    if not ok:
                        break
                    fallback_writer.write(f)
            finally:
                fallback_cap.release()
                fallback_writer.release()
    finally:
        if os.path.isfile(temp_path):
            os.remove(temp_path)

    processing_time_s = round(time.perf_counter() - start_t, 2)
    avg_latency_ms = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
    effective_fps = round(1000.0 / avg_latency_ms, 1) if avg_latency_ms > 0 else 0.0

    return {
        "message": "Video processing completed!",
        "processed_video": output_filename,
        "frames_processed": frame_count,
        "detections_found": detection_count,
        "alert_events": alert_events,
        "allowed_events": allowed_events,
        "wheelchair_exemptions": wheelchair_exemptions,
        "processing_time_s": processing_time_s,
        "avg_latency_ms": avg_latency_ms,
        "fps": effective_fps,
        "ffmpeg_used": ffmpeg_path is not None,
    }
