"""Live webcam MJPEG streaming with async background ID + wheelchair detection."""

from collections import deque
import threading
import time
from typing import Any, Deque, Iterator, Optional

import cv2

from access_service import StateSmoother
from config import MODEL_CONFIG
from decision import BANNER_OPEN, STATE_ALLOWED
from detection import detect_frame, draw_detection_overlays


camera: Optional[cv2.VideoCapture] = None

live_status: dict[str, Any] = {
    "active": False,
    "state": STATE_ALLOWED,
    "siren_status": "NO SIREN",
    "banner": BANNER_OPEN,
    "lecturer_count": 0,
    "badge_count": 0,
    "student_count": 0,
    "no_id_count": 0,
    "non_exempt_count": 0,
    "exempt_count": 0,
    "accompanied_count": 0,
    "wheelchair_count": 0,
    "avg_latency_ms": 0.0,
    "fps": 0.0,
}


def get_live_status() -> dict[str, Any]:
    """Return the latest live camera monitoring state and performance metrics."""
    return live_status


def generate_camera_frames() -> Iterator[bytes]:
    """Yield MJPEG frames while running YOLO inference asynchronously in a worker thread."""
    global camera, live_status

    if camera is not None:
        camera.release()
        camera = None

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to access webcam.")

    camera = cap
    live_status = {
        "active": True,
        "state": STATE_ALLOWED,
        "siren_status": "NO SIREN",
        "banner": BANNER_OPEN,
        "lecturer_count": 0,
        "badge_count": 0,
        "student_count": 0,
        "non_exempt_count": 0,
        "exempt_count": 0,
        "accompanied_count": 0,
        "wheelchair_count": 0,
        "avg_latency_ms": 0.0,
        "fps": 0.0,
    }

    state_lock = threading.Lock()
    latest_frame = None
    latest_frame_seq = 0
    cached_result: dict[str, Any] = {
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
    cached_smoothed: dict[str, Any] = {
        "state": STATE_ALLOWED,
        "siren_status": "NO SIREN",
        "banner": BANNER_OPEN,
    }
    stop_event = threading.Event()

    def detection_worker() -> None:
        nonlocal cached_result, cached_smoothed
        global live_status

        smoother = StateSmoother()
        latencies: Deque[float] = deque(maxlen=20)
        inferred_index = 0
        last_processed_seq = -1
        skip_n = max(1, MODEL_CONFIG.inference_frame_skip)

        while not stop_event.is_set() and camera is cap:
            with state_lock:
                seq = latest_frame_seq
                if (
                    latest_frame is None
                    or seq == last_processed_seq
                    or (seq % skip_n != 0 and last_processed_seq != -1)
                ):
                    frame_copy = None
                else:
                    frame_copy = latest_frame.copy()
                    last_processed_seq = seq

            if frame_copy is None:
                time.sleep(0.015)
                continue

            result = detect_frame(frame_copy, frame_index=inferred_index)
            inferred_index += 1
            smoothed = smoother.update(result, source="live")

            latencies.append(result["latency_ms"])
            avg_ms = round(sum(latencies) / len(latencies), 1)
            eff_fps = round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0

            with state_lock:
                cached_result = result
                cached_smoothed = smoothed
                live_status = {
                    "active": True,
                    "state": smoothed["state"],
                    "siren_status": smoothed["siren_status"],
                    "banner": smoothed["banner"],
                    "lecturer_count": smoothed["lecturer_count"],
                    "badge_count": smoothed["badge_count"],
                    "student_count": smoothed["student_count"],
                    "no_id_count": smoothed["no_id_count"],
                    "non_exempt_count": smoothed["non_exempt_count"],
                    "exempt_count": smoothed["exempt_count"],
                    "accompanied_count": smoothed["accompanied_count"],
                    "wheelchair_count": smoothed["wheelchair_count"],
                    "avg_latency_ms": avg_ms,
                    "fps": eff_fps,
                }

    worker = threading.Thread(target=detection_worker, daemon=True)
    worker.start()

    try:
        while camera is cap and cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            with state_lock:
                latest_frame = frame
                latest_frame_seq += 1
                res_snapshot = cached_result
                smooth_snapshot = cached_smoothed

            draw_detection_overlays(
                frame,
                res_snapshot,
                state=smooth_snapshot["state"],
                banner=smooth_snapshot["banner"],
            )

            encoded_ok, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 70],
            )
            if not encoded_ok:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )
    finally:
        stop_event.set()
        cap.release()
        if camera is cap:
            camera = None
            live_status["active"] = False
            live_status["state"] = STATE_ALLOWED
            live_status["siren_status"] = "NO SIREN"
            live_status["banner"] = BANNER_OPEN


def stop_camera() -> None:
    """Stop the active webcam capture."""
    global camera
    if camera is not None:
        camera.release()
        camera = None
    live_status["active"] = False
    live_status["state"] = STATE_ALLOWED
    live_status["siren_status"] = "NO SIREN"
    live_status["banner"] = BANNER_OPEN
    print("Camera stopped.")
