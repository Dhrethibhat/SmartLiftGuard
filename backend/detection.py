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
    """Load either the combined ID model or the 3 separate ID models, plus wheelchair & person."""
    models.clear()
    model_errors.clear()

    combined_name = MODEL_CONFIG.combined_id_model.strip()
    combined_path = os.path.join(MODEL_DIR, combined_name) if combined_name else ""
    if combined_name and os.path.exists(combined_path):
        _load_single_model("id_combined", combined_name)
    else:
        for key in ("lecturer_id", "badge", "student_id"):
            _load_single_model(key, ACTIVE_MODEL_FILES[key])

    _load_single_model("wheelchair", ACTIVE_MODEL_FILES["wheelchair"])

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


def _detect_chest_lanyard(
    frame: np.ndarray,
    person_box: list[float],
) -> Optional[dict[str, Any]]:
    """Detect narrow vertical red/maroon (student) or bright-blue (lecturer) lanyard straps.

    Runs inside the central chest region of a detected person box. Stricter geometry
    and brightness thresholds are applied to blue straps so dark or solid-blue shirts
    do not falsely grant lecturer access.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in person_box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    pw, ph = x2 - x1, y2 - y1
    if pw < 30 or ph < 40:
        return None

    cx1 = x1 + int(pw * 0.22)
    cx2 = x2 - int(pw * 0.22)
    cy1 = y1 + int(ph * 0.28)
    cy2 = y1 + int(ph * 0.92)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    roi = frame[cy1:cy2, cx1:cx2]
    rh, rw = roi.shape[:2]
    roi_area = max(1, rh * rw)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    kernel = np.ones((3, 3), np.uint8)

    def find_straps(
        mask: np.ndarray,
        max_w_ratio: float,
        min_h_ratio: float,
        min_aspect: float,
        max_fill_ratio: float,
    ) -> list[tuple[int, int, int, int]]:
        if (np.count_nonzero(mask) / roi_area) > max_fill_ratio:
            return []
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        min_area = max(100, roi_area * 0.006)
        for c in contours:
            bx, by, bw, bh = cv2.boundingRect(c)
            if cv2.contourArea(c) < min_area:
                continue
            if bh >= rh * min_h_ratio and bw <= rw * max_w_ratio and (bh / max(bw, 1)) >= min_aspect:
                boxes.append((bx, by, bx + bw, by + bh))
        return boxes

    red_mask = (
        cv2.inRange(hsv, (0, 85, 80), (14, 255, 255))
        | cv2.inRange(hsv, (155, 85, 80), (180, 255, 255))
    )
    blue_mask = cv2.inRange(hsv, (95, 90, 140), (130, 255, 255))

    red_total = int(np.count_nonzero(red_mask))
    blue_total = int(np.count_nonzero(blue_mask))

    red_straps = find_straps(red_mask, max_w_ratio=0.38, min_h_ratio=0.20, min_aspect=1.5, max_fill_ratio=0.45)
    blue_straps = find_straps(blue_mask, max_w_ratio=0.22, min_h_ratio=0.28, min_aspect=2.2, max_fill_ratio=0.22)

    if red_straps and red_total > blue_total * 2.0:
        ux1 = min(b[0] for b in red_straps) + cx1
        uy1 = min(b[1] for b in red_straps) + cy1
        ux2 = max(b[2] for b in red_straps) + cx1
        uy2 = max(b[3] for b in red_straps) + cy1
        return {
            "model": "student_id",
            "class_name": "Red_idcard",
            "confidence": 0.78 if len(red_straps) >= 2 else 0.65,
            "box": [float(ux1), float(uy1), float(ux2), float(uy2)],
        }

    if blue_straps and blue_total > red_total * 2.5:
        ux1 = min(b[0] for b in blue_straps) + cx1
        uy1 = min(b[1] for b in blue_straps) + cy1
        ux2 = max(b[2] for b in blue_straps) + cx1
        uy2 = max(b[3] for b in blue_straps) + cy1
        return {
            "model": "lecturer_id",
            "class_name": "lecturer",
            "confidence": 0.76 if len(blue_straps) >= 2 else 0.68,
            "box": [float(ux1), float(uy1), float(ux2), float(uy2)],
        }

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

    # 2–4. Combined ID model (fast path after retraining) OR separate ID models
    lecturers: list[dict[str, Any]] = []
    badges: list[dict[str, Any]] = []
    students: list[dict[str, Any]] = []
    should_run_student = True

    if "id_combined" in models:
        all_id_classes = (
            MODEL_CONFIG.lecturer_classes
            + MODEL_CONFIG.badge_classes
            + MODEL_CONFIG.student_id_classes
        )
        min_conf = min(
            MODEL_CONFIG.lecturer_conf,
            MODEL_CONFIG.badge_conf,
            MODEL_CONFIG.student_id_conf,
        )
        combined_dets = _predict_boxes(
            "id_combined",
            frame,
            conf=min_conf,
            accepted_classes=all_id_classes,
            imgsz=MODEL_CONFIG.imgsz,
            max_area_ratio=MODEL_CONFIG.max_id_area_ratio,
        )
        for det in combined_dets:
            cname = det["class_name"].lower()
            if cname in MODEL_CONFIG.lecturer_classes and det["confidence"] >= MODEL_CONFIG.lecturer_conf:
                det["model"] = "lecturer_id"
                lecturers.append(det)
            elif cname in MODEL_CONFIG.badge_classes and det["confidence"] >= MODEL_CONFIG.badge_conf:
                det["model"] = "badge"
                badges.append(det)
            elif cname in MODEL_CONFIG.student_id_classes and det["confidence"] >= MODEL_CONFIG.student_id_conf:
                det["model"] = "student_id"
                students.append(det)
    else:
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
        if not lecturers:
            badges = _predict_boxes(
                "badge",
                frame,
                conf=MODEL_CONFIG.badge_conf,
                accepted_classes=MODEL_CONFIG.badge_classes,
                imgsz=MODEL_CONFIG.imgsz,
                max_area_ratio=MODEL_CONFIG.max_id_area_ratio,
            )

        # 4. Student ID (red/maroon ID) — optionally skip broken legacy yolo26s student_id.pt
        #    when lanyard fallback is enabled (massive FPS boost; use id_combined.pt when retrained).
        students = list(reclassified_students)
        should_run_student = (
            MODEL_CONFIG.student_id_frame_skip <= 1
            or frame_index % MODEL_CONFIG.student_id_frame_skip == 0
        )
        if should_run_student and (
            MODEL_CONFIG.run_legacy_student_model or not MODEL_CONFIG.enable_lanyard_fallback
        ):
            students.extend(_predict_boxes(
                "student_id",
                frame,
                conf=MODEL_CONFIG.student_id_conf,
                accepted_classes=MODEL_CONFIG.student_id_classes,
                imgsz=MODEL_CONFIG.student_id_imgsz,
                max_area_ratio=MODEL_CONFIG.max_id_area_ratio,
            ))

        # 4b. Strap-geometry lanyard fallback inside each detected person's chest ROI
        if MODEL_CONFIG.enable_lanyard_fallback and detected_persons and not students and not lecturers:
            for person in detected_persons:
                lanyard = _detect_chest_lanyard(frame, person["box"])
                if lanyard is None:
                    continue
                if lanyard["model"] == "student_id":
                    students.append(lanyard)
                elif lanyard["model"] == "lecturer_id":
                    lecturers.append(lanyard)

    has_authorized = bool(lecturers or badges)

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
