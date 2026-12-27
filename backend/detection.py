"""ID-based YOLO detection pipeline (lecturer ID, badge ID, student ID, wheelchair)."""

import os
import time
from typing import Any, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from config import BASE_DIR, MODEL_CONFIG, MODEL_DIR, RULES_CONFIG
from matching import is_student_exempt


models: dict[str, Any] = {}
model_errors: dict[str, str] = {}

ACTIVE_MODEL_FILES: dict[str, str] = {
    "lecturer_id": MODEL_CONFIG.lecturer_model,
    "badge": MODEL_CONFIG.badge_model,
    "student_id": MODEL_CONFIG.student_id_model,
    "wheelchair": MODEL_CONFIG.wheelchair_model,
}


def _resolve_model_path(pt_filename: str) -> str:
    """Resolve optional ONNX/OpenVINO path if enabled, falling back to .pt."""
    pt_path = os.path.join(MODEL_DIR, pt_filename)
    if not MODEL_CONFIG.use_optimized_cpu_weights:
        return pt_path

    stem, _ = os.path.splitext(pt_path)
    opt_path = f"{stem}.onnx" if MODEL_CONFIG.optimized_format == "onnx" else f"{stem}_openvino_model"
    return opt_path if os.path.exists(opt_path) else pt_path


def _load_single_model(key: str, filename: str) -> None:
    """Load one YOLO model and record any missing/load error without crashing."""
    pt_path = os.path.join(MODEL_DIR, filename)
    resolved_path = _resolve_model_path(filename)

    if not os.path.exists(resolved_path) and not os.path.exists(pt_path):
        msg = f"Missing model file: {pt_path}"
        model_errors[key] = msg
        print(msg)
        return

    try:
        models[key] = YOLO(resolved_path, task="detect")
        print(f"{key} model loaded successfully from {os.path.basename(resolved_path)}!")
    except Exception as error:
        if resolved_path != pt_path and os.path.exists(pt_path):
            try:
                models[key] = YOLO(pt_path, task="detect")
                print(f"{key} model loaded via .pt fallback!")
                return
            except Exception as fallback_err:
                error = fallback_err
        msg = f"Error loading {key} model: {error}"
        model_errors[key] = msg
        print(msg)


def warmup_models() -> None:
    """Warm up all loaded models once at startup with a dummy frame."""
    dummy = np.zeros((MODEL_CONFIG.imgsz, MODEL_CONFIG.imgsz, 3), dtype=np.uint8)
    for key, model in models.items():
        try:
            if key == "student_id":
                imgsz = MODEL_CONFIG.student_id_imgsz
            elif key == "person":
                imgsz = MODEL_CONFIG.person_imgsz
            else:
                imgsz = MODEL_CONFIG.imgsz
            model.predict(source=dummy, imgsz=imgsz, verbose=False)
        except Exception as error:
            print(f"Warmup warning for {key}: {error}")


def load_models() -> dict[str, Any]:
    """Load the 4 ID/wheelchair models plus yolov8n person fallback for no-ID detection."""
    models.clear()
    model_errors.clear()

    for key, filename in ACTIVE_MODEL_FILES.items():
        _load_single_model(key, filename)

    # Load yolov8n.pt from backend/ (or models/) to detect people with NO ID (no ByteTrack)
    person_path = os.path.join(BASE_DIR, MODEL_CONFIG.person_model)
    if not os.path.exists(person_path):
        person_path = os.path.join(MODEL_DIR, MODEL_CONFIG.person_model)
    if not os.path.exists(person_path):
        person_path = MODEL_CONFIG.person_model
    try:
        models["person"] = YOLO(person_path, task="detect")
        print(f"person model loaded successfully from {os.path.basename(person_path)}!")
    except Exception as error:
        msg = f"Error loading person model: {error}"
        model_errors["person"] = msg
        print(msg)

    warmup_models()
    return models


def get_model_status() -> dict[str, Any]:
    """Return loaded model names and any missing/load errors for the dashboard."""
    return {
        "loaded_models": list(models.keys()),
        "errors": dict(model_errors),
        "healthy": len(model_errors) == 0 and len(models) > 0,
    }


def _classify_id_box_color(frame: np.ndarray, box: list[float]) -> Optional[str]:
    """Return 'blue', 'red', or None by comparing vivid blue vs red/maroon pixels on/above an ID box."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    # Sample slightly above the box (lanyard strap) through upper 75% of box (card/strap)
    rx1 = max(0, x1 + int(bw * 0.08))
    rx2 = min(width, x2 - int(bw * 0.08))
    ry1 = max(0, y1 - int(bh * 0.20))
    ry2 = min(height, y1 + int(bh * 0.75))
    if rx2 <= rx1 or ry2 <= ry1:
        return None

    roi_hsv = cv2.cvtColor(frame[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    red_mask = (
        cv2.inRange(roi_hsv, (0, 80, 75), (14, 255, 255))
        | cv2.inRange(roi_hsv, (155, 80, 75), (180, 255, 255))
    )
    # Require V>=140 for blue so cool-lit dark/black shirts (V~95-125) never fake a blue lanyard
    blue_mask = cv2.inRange(roi_hsv, (95, 80, 140), (130, 255, 255))

    red_px = int(np.count_nonzero(red_mask))
    blue_px = int(np.count_nonzero(blue_mask))
    min_px = max(30, int(roi_hsv.shape[0] * roi_hsv.shape[1] * 0.01))

    if red_px >= min_px and red_px > blue_px * 1.2:
        return "red"
    if blue_px >= min_px and blue_px > red_px * 1.2:
        return "blue"
    return None


def _predict_boxes(
    model_key: str,
    frame: np.ndarray,
    conf: float,
    accepted_classes: tuple[str, ...],
    imgsz: int,
    max_area_ratio: Optional[float] = None,
) -> list[dict[str, Any]]:
    """Run a single YOLO model on `frame`, filtering by class and max relative box area."""
    detections: list[dict[str, Any]] = []
    model = models.get(model_key)
    if model is None:
        return detections

    height, width = frame.shape[:2]
    frame_area = max(1.0, float(width * height))

    try:
        results = model.predict(
            source=frame,
            conf=conf,
            imgsz=imgsz,
            verbose=False,
        )
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = str(model.names[class_id])
                if accepted_classes and class_name.lower() not in accepted_classes:
                    continue

                coords = [float(v) for v in box.xyxy[0].tolist()]
                if max_area_ratio is not None:
                    box_w = max(0.0, coords[2] - coords[0])
                    box_h = max(0.0, coords[3] - coords[1])
                    if (box_w * box_h) / frame_area > max_area_ratio:
                        continue

                detections.append({
                    "model": model_key,
                    "class_name": class_name,
                    "confidence": round(confidence, 3),
                    "box": coords,
                })
    except Exception as error:
        print(f"Detection error in {model_key}: {error}")

    return detections


def detect_frame(
    frame: Optional[np.ndarray],
    frame_index: int = 0,
) -> dict[str, Any]:
    """Run efficient ID-based detection with accompanied-student and wheelchair exemptions.

    Per inferred frame order:
      1. lecturer_id.pt (blue ID) — fast check.
      2. badge.pt — skipped if a lecturer was already detected (early exit for speed).
      3. student_id.pt (red/maroon ID) — runs every `student_id_frame_skip` inferred frames.
      4. wheelchair.pt — runs ONLY if a student was detected AND no lecturer/badge is present.
    """
    t0 = time.perf_counter()

    if frame is None:
        return {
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

    # 1. Fast person gate (no ByteTrack, imgsz=320): empty frame exits immediately (~90 ms).
    detected_persons: list[dict[str, Any]] = []
    if "person" in models:
        detected_persons = _predict_boxes(
            "person",
            frame,
            conf=MODEL_CONFIG.person_conf,
            accepted_classes=MODEL_CONFIG.person_classes,
            imgsz=MODEL_CONFIG.person_imgsz,
        )
        if not detected_persons:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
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
                "latency_ms": latency_ms,
            }

    # 2. Lecturer ID (blue ID) — verify lanyard/card color when enabled so red/maroon student IDs
    #    cannot be misclassified as authorized lecturers by the single-class lecturer_id.pt model.
    raw_lecturers = _predict_boxes(
        "lecturer_id",
        frame,
        conf=MODEL_CONFIG.lecturer_conf,
        accepted_classes=MODEL_CONFIG.lecturer_classes,
        imgsz=MODEL_CONFIG.imgsz,
        max_area_ratio=MODEL_CONFIG.max_id_area_ratio,
    )
    lecturers: list[dict[str, Any]] = []
    reclassified_students: list[dict[str, Any]] = []
    for det in raw_lecturers:
        if MODEL_CONFIG.enable_id_color_check:
            color = _classify_id_box_color(frame, det["box"])
            if color == "red":
                reclassified_students.append({
                    "model": "student_id",
                    "class_name": "Red_idcard",
                    "confidence": det["confidence"],
                    "box": det["box"],
                })
                continue
            if color is None:
                # Reject ambiguous/unverified boxes rather than falsely allowing entry
                continue
        lecturers.append(det)

    # 3. Badge ID (only if no lecturer already found)
    badges: list[dict[str, Any]] = []
    if not lecturers:
        badges = _predict_boxes(
            "badge",
            frame,
            conf=MODEL_CONFIG.badge_conf,
            accepted_classes=MODEL_CONFIG.badge_classes,
            imgsz=MODEL_CONFIG.imgsz,
            max_area_ratio=MODEL_CONFIG.max_id_area_ratio,
        )

    has_authorized = bool(lecturers or badges)

    # 4. Student ID (red/maroon ID)
    students: list[dict[str, Any]] = list(reclassified_students)
    should_run_student = (
        MODEL_CONFIG.student_id_frame_skip <= 1
        or frame_index % MODEL_CONFIG.student_id_frame_skip == 0
    )
    if should_run_student:
        students.extend(_predict_boxes(
            "student_id",
            frame,
            conf=MODEL_CONFIG.student_id_conf,
            accepted_classes=MODEL_CONFIG.student_id_classes,
            imgsz=MODEL_CONFIG.student_id_imgsz,
            max_area_ratio=MODEL_CONFIG.max_id_area_ratio,
        ))

    # 5. Person present with NO ID detected (not allowed unless overlapping a wheelchair)
    no_id_persons: list[dict[str, Any]] = []
    if not has_authorized and not students and should_run_student:
        no_id_persons = detected_persons

    # 6. Wheelchair — ONLY if a student ID OR no-ID person was detected AND no lecturer/badge is present
    wheelchairs: list[dict[str, Any]] = []
    if (students or no_id_persons) and not has_authorized:
        wheelchairs = _predict_boxes(
            "wheelchair",
            frame,
            conf=MODEL_CONFIG.wheelchair_conf,
            accepted_classes=MODEL_CONFIG.wheelchair_classes,
            imgsz=MODEL_CONFIG.imgsz,
        )

    wheelchair_boxes = [wc["box"] for wc in wheelchairs]

    non_exempt_count = 0
    exempt_count = 0
    accompanied_count = 0
    no_id_denied_count = 0
    exempt_no_id_count = 0

    for student in students:
        if has_authorized:
            student["accompanied"] = True
            student["exempt"] = False
            accompanied_count += 1
        elif is_student_exempt(
            student["box"],
            wheelchair_boxes,
            overlap_threshold=RULES_CONFIG.wheelchair_overlap,
            expand_up=RULES_CONFIG.wheelchair_expand_up,
        ):
            student["accompanied"] = False
            student["exempt"] = True
            exempt_count += 1
        else:
            student["accompanied"] = False
            student["exempt"] = False
            non_exempt_count += 1

    for person in no_id_persons:
        if is_student_exempt(
            person["box"],
            wheelchair_boxes,
            overlap_threshold=RULES_CONFIG.wheelchair_overlap,
            expand_up=RULES_CONFIG.wheelchair_expand_up,
        ):
            person["exempt"] = True
            exempt_no_id_count += 1
        else:
            person["exempt"] = False
            no_id_denied_count += 1

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "lecturers": lecturers,
        "badges": badges,
        "students": students,
        "no_id_persons": no_id_persons,
        "wheelchairs": wheelchairs,
        "lecturer_count": len(lecturers),
        "badge_count": len(badges),
        "student_count": len(students),
        "no_id_count": no_id_denied_count,
        "non_exempt_count": non_exempt_count,
        "exempt_count": exempt_count,
        "exempt_no_id_count": exempt_no_id_count,
        "accompanied_count": accompanied_count,
        "has_authorized": has_authorized,
        "has_non_exempt_student": (non_exempt_count + no_id_denied_count) > 0,
        "student_checked": should_run_student,
        "latency_ms": latency_ms,
    }


def _draw_tag(frame: np.ndarray, text: str, x: int, y: int, bg_color: tuple[int, int, int]) -> None:
    """Draw a filled label tag above a bounding box, clamped below the top banner."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top_y = max(y - th - 10, 40)
    cv2.rectangle(frame, (x, top_y), (x + tw + 10, top_y + th + baseline + 6), bg_color, -1)
    cv2.putText(frame, text, (x + 5, top_y + th + 3), font, scale, (255, 255, 255), thickness)


def draw_detection_overlays(
    frame: np.ndarray,
    detection_result: dict[str, Any],
    state: str,
    banner: str,
) -> np.ndarray:
    """Draw lecturer (blue), badge (purple), wheelchair (cyan/blue), student boxes, and banner."""
    blue = (230, 120, 0)     # BGR blue (Lecturer ID)
    purple = (180, 40, 160)  # BGR purple (Badge ID)
    wc_blue = (220, 160, 0)  # BGR cyan-blue (Wheelchair / Exempt)
    green = (0, 180, 70)     # BGR green (Allowed / Accompanied)
    red = (0, 0, 230)        # BGR red (Denied Student)

    for lec in detection_result.get("lecturers", []):
        x1, y1, x2, y2 = map(int, lec["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), blue, 3)
        _draw_tag(frame, f"LECTURER ID ({lec['confidence']:.2f})", x1, y1, blue)

    for badge in detection_result.get("badges", []):
        x1, y1, x2, y2 = map(int, badge["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), purple, 3)
        _draw_tag(frame, f"BADGE ID ({badge['confidence']:.2f})", x1, y1, purple)

    for wc in detection_result.get("wheelchairs", []):
        x1, y1, x2, y2 = map(int, wc["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), wc_blue, 2)
        _draw_tag(frame, f"WHEELCHAIR ({wc['confidence']:.2f})", x1, y1, wc_blue)

    has_lecturer = bool(detection_result.get("lecturers"))
    for student in detection_result.get("students", []):
        x1, y1, x2, y2 = map(int, student["box"])
        if student.get("accompanied"):
            who = "LECTURER" if has_lecturer else "BADGE"
            cv2.rectangle(frame, (x1, y1), (x2, y2), green, 3)
            _draw_tag(frame, f"STUDENT - ALLOWED (WITH {who})", x1, y1, green)
        elif student.get("exempt"):
            cv2.rectangle(frame, (x1, y1), (x2, y2), wc_blue, 3)
            _draw_tag(frame, f"EXEMPT (WHEELCHAIR) ({student['confidence']:.2f})", x1, y1, wc_blue)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), red, 3)
            _draw_tag(frame, f"STUDENT ID - NOT ALLOWED ({student['confidence']:.2f})", x1, y1, red)

    for person in detection_result.get("no_id_persons", []):
        x1, y1, x2, y2 = map(int, person["box"])
        if person.get("exempt"):
            cv2.rectangle(frame, (x1, y1), (x2, y2), wc_blue, 3)
            _draw_tag(frame, f"EXEMPT (WHEELCHAIR) ({person['confidence']:.2f})", x1, y1, wc_blue)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), red, 3)
            _draw_tag(frame, f"NO ID - NOT ALLOWED ({person['confidence']:.2f})", x1, y1, red)

    if state == "NOT ALLOWED":
        banner_color = red
    elif "WHEELCHAIR" in banner:
        banner_color = wc_blue
    else:
        banner_color = green

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), banner_color, -1)
    cv2.putText(frame, banner, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame
