"""Student-only YOLO detection pipeline with wheelchair exemption."""

import os
import time
from typing import Any, Optional

import cv2
import numpy as np
from ultralytics import YOLO

from config import MODEL_CONFIG, MODEL_DIR, RULES_CONFIG
from matching import is_student_exempt


models: dict[str, Any] = {}
model_errors: dict[str, str] = {}


def _resolve_model_path(pt_filename: str) -> str:
    """Resolve optional ONNX/OpenVINO path if enabled, falling back to .pt."""
    pt_path = os.path.join(MODEL_DIR, pt_filename)
    if not MODEL_CONFIG.use_optimized_cpu_weights:
        return pt_path

    stem, _ = os.path.splitext(pt_path)
    if MODEL_CONFIG.optimized_format == "onnx":
        opt_path = f"{stem}.onnx"
    else:
        opt_path = f"{stem}_openvino_model"

    if os.path.exists(opt_path):
        return opt_path
    return pt_path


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
            model.predict(source=dummy, imgsz=MODEL_CONFIG.imgsz, verbose=False)
        except Exception as error:
            print(f"Warmup warning for {key}: {error}")


def load_models() -> dict[str, Any]:
    """Load only the active student-mode models (uniform, student_id, wheelchair) and warm up."""
    models.clear()
    model_errors.clear()

    if MODEL_CONFIG.combined_student_model:
        _load_single_model("student_combined", MODEL_CONFIG.combined_student_model)
    else:
        _load_single_model("uniform", MODEL_CONFIG.uniform_model)
        _load_single_model("student_id", MODEL_CONFIG.student_id_model)

    _load_single_model("wheelchair", MODEL_CONFIG.wheelchair_model)
    warmup_models()
    return models


def get_model_status() -> dict[str, Any]:
    """Return loaded model names and any missing/load errors for the dashboard."""
    return {
        "loaded_models": list(models.keys()),
        "errors": dict(model_errors),
        "healthy": len(model_errors) == 0 and len(models) > 0,
    }


def _predict_boxes(
    model_key: str,
    frame: np.ndarray,
    conf: float,
    accepted_classes: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Run a single YOLO model on `frame` and filter to `accepted_classes`."""
    detections: list[dict[str, Any]] = []
    model = models.get(model_key)
    if model is None:
        return detections

    try:
        results = model.predict(
            source=frame,
            conf=conf,
            imgsz=MODEL_CONFIG.imgsz,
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
                detections.append({
                    "model": model_key,
                    "class_name": class_name,
                    "confidence": round(confidence, 3),
                    "box": [float(v) for v in box.xyxy[0].tolist()],
                })
    except Exception as error:
        print(f"Detection error in {model_key}: {error}")

    return detections


def detect_frame(
    frame: Optional[np.ndarray],
    frame_index: int = 0,
) -> dict[str, Any]:
    """Run student-only detection with wheelchair exemption on one frame.

    Order per inferred frame:
      1. uniform.pt (or combined 2-class model) on full frame; early exit if uniform found.
      2. Otherwise student_id.pt every `student_id_frame_skip` frames.
      3. Only if >=1 student detected, run wheelchair.pt and mark overlapping students exempt.
    """
    t0 = time.perf_counter()

    if frame is None:
        return {
            "students": [],
            "wheelchairs": [],
            "non_exempt_count": 0,
            "exempt_count": 0,
            "has_non_exempt_student": False,
            "latency_ms": 0.0,
        }

    student_detections: list[dict[str, Any]] = []

    if "student_combined" in models:
        combined = _predict_boxes(
            "student_combined",
            frame,
            conf=min(MODEL_CONFIG.uniform_conf, MODEL_CONFIG.student_id_conf),
            accepted_classes=MODEL_CONFIG.uniform_classes + MODEL_CONFIG.student_id_classes,
        )
        for det in combined:
            cname = det["class_name"].lower()
            threshold = (
                MODEL_CONFIG.student_id_conf
                if cname in MODEL_CONFIG.student_id_classes
                else MODEL_CONFIG.uniform_conf
            )
            if det["confidence"] >= threshold:
                student_detections.append(det)
    else:
        # 1a. Uniform first (fast early exit if student uniform detected)
        uniform_dets = _predict_boxes(
            "uniform",
            frame,
            conf=MODEL_CONFIG.uniform_conf,
            accepted_classes=MODEL_CONFIG.uniform_classes,
        )
        student_detections.extend(uniform_dets)

        # 1b. Student ID only if no uniform detected, and only every Nth inferred frame
        if not student_detections and (
            MODEL_CONFIG.student_id_frame_skip <= 1
            or frame_index % MODEL_CONFIG.student_id_frame_skip == 0
        ):
            id_dets = _predict_boxes(
                "student_id",
                frame,
                conf=MODEL_CONFIG.student_id_conf,
                accepted_classes=MODEL_CONFIG.student_id_classes,
            )
            student_detections.extend(id_dets)

    # 1c. Only run wheelchair.pt if at least one student was detected
    wheelchair_detections: list[dict[str, Any]] = []
    if student_detections:
        wheelchair_detections = _predict_boxes(
            "wheelchair",
            frame,
            conf=MODEL_CONFIG.wheelchair_conf,
            accepted_classes=MODEL_CONFIG.wheelchair_classes,
        )

    wheelchair_boxes = [wc["box"] for wc in wheelchair_detections]

    # 1d. Mark each student as EXEMPT or non-exempt independently
    non_exempt_count = 0
    exempt_count = 0
    for student in student_detections:
        exempt = is_student_exempt(
            student["box"],
            wheelchair_boxes,
            overlap_threshold=RULES_CONFIG.wheelchair_overlap,
            expand_up=RULES_CONFIG.wheelchair_expand_up,
        )
        student["exempt"] = exempt
        if exempt:
            exempt_count += 1
        else:
            non_exempt_count += 1

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "students": student_detections,
        "wheelchairs": wheelchair_detections,
        "non_exempt_count": non_exempt_count,
        "exempt_count": exempt_count,
        "has_non_exempt_student": non_exempt_count > 0,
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
    """Draw wheelchair (blue), exempt student (blue), non-exempt student (red), and top banner."""
    blue = (230, 140, 0)   # BGR blue
    red = (0, 0, 230)      # BGR red
    green = (0, 180, 70)   # BGR green

    for wc in detection_result.get("wheelchairs", []):
        x1, y1, x2, y2 = map(int, wc["box"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), blue, 2)
        _draw_tag(frame, "WHEELCHAIR", x1, y1, blue)

    for student in detection_result.get("students", []):
        x1, y1, x2, y2 = map(int, student["box"])
        if student.get("exempt"):
            cv2.rectangle(frame, (x1, y1), (x2, y2), blue, 3)
            _draw_tag(frame, "EXEMPT", x1, y1, blue)
        else:
            cname = str(student.get("class_name", "")).lower()
            if cname in MODEL_CONFIG.uniform_classes or student.get("model") == "uniform":
                tag_name = "UNIFORM DETECTED - NOT ALLOWED"
            elif cname in MODEL_CONFIG.student_id_classes or student.get("model") == "student_id":
                tag_name = "STUDENT ID - NOT ALLOWED"
            else:
                tag_name = "STUDENT DETECTED - NOT ALLOWED"
            label = f"{tag_name} ({student['confidence']:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), red, 3)
            _draw_tag(frame, label, x1, y1, red)

    if state == "NOT ALLOWED":
        banner_color = red
    elif "WHEELCHAIR" in banner:
        banner_color = blue
    else:
        banner_color = green

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), banner_color, -1)
    cv2.putText(frame, banner, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return frame
