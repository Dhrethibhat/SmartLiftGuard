"""Centralized configuration for SmartLiftGuard (ID-based access control + wheelchair exemption)."""

from dataclasses import dataclass
import os


BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR: str = os.path.join(BASE_DIR, "models")
DB_PATH: str = os.path.join(BASE_DIR, "database", "smartlift.db")
UPLOAD_DIR: str = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR: str = os.path.join(BASE_DIR, "processed_videos")


@dataclass(frozen=True)
class ModelConfig:
    """Model paths, accepted classes, confidence thresholds, and performance settings."""

    # Optional single combined YOLOv8n model (classes: student_id, lecturer_id, badge_id).
    # When set and the file exists in backend/models/, it replaces lecturer_id.pt,
    # badge.pt, and student_id.pt automatically for higher accuracy and much higher FPS.
    combined_id_model: str = os.environ.get("SLG_COMBINED_ID_MODEL", "")

    lecturer_model: str = os.environ.get("SLG_LECTURER_MODEL", "lecturer_id.pt")
    badge_model: str = os.environ.get("SLG_BADGE_MODEL", "badge.pt")
    student_id_model: str = os.environ.get("SLG_STUDENT_ID_MODEL", "student_id.pt")
    wheelchair_model: str = os.environ.get("SLG_WHEELCHAIR_MODEL", "wheelchair.pt")
    person_model: str = os.environ.get("SLG_PERSON_MODEL", "yolov8n.pt")

    # Optional ONNX / OpenVINO export usage on CPU (auto-falls back to .pt)
    use_optimized_cpu_weights: bool = (
        os.environ.get("SLG_USE_OPTIMIZED_CPU", "false").lower() == "true"
    )
    optimized_format: str = os.environ.get("SLG_OPTIMIZED_FORMAT", "openvino")  # "openvino" or "onnx"

    # Per-model confidence thresholds
    lecturer_conf: float = float(os.environ.get("SLG_LECTURER_CONF", "0.70"))
    badge_conf: float = float(os.environ.get("SLG_BADGE_CONF", "0.70"))
    student_id_conf: float = float(os.environ.get("SLG_STUDENT_ID_CONF", "0.45"))
    wheelchair_conf: float = float(os.environ.get("SLG_WHEELCHAIR_CONF", "0.75"))
    person_conf: float = float(os.environ.get("SLG_PERSON_CONF", "0.50"))

    # Verify lecturer_id boxes by red/maroon vs blue lanyard/card color
    # (prevents single-class lecturer_id.pt from allowing red/maroon student IDs).
    enable_id_color_check: bool = (
        os.environ.get("SLG_ENABLE_ID_COLOR_CHECK", "true").lower() == "true"
    )

    # Strap-geometry lanyard detector inside each detected person's chest ROI.
    # Used when id_combined_model is not loaded (fixes broken legacy student_id.pt).
    enable_lanyard_fallback: bool = (
        os.environ.get("SLG_ENABLE_LANYARD_FALLBACK", "true").lower() == "true"
    )
    # Disabled by default when fallback is active because the legacy student_id.pt
    # (yolo26s, 19.4 MB) collapses to 'unlabeled' and cuts FPS to ~0.2 FPS.
    run_legacy_student_model: bool = (
        os.environ.get("SLG_RUN_LEGACY_STUDENT_MODEL", "false").lower() == "true"
    )

    # Accepted class names (lowercase). Excludes 'unlabeled' and non-wheelchair mobility classes.
    lecturer_classes: tuple[str, ...] = ("lecturer", "blue_idcard", "lecturer_id")
    badge_classes: tuple[str, ...] = ("batch", "badge", "badge_id", "hod_badge")
    student_id_classes: tuple[str, ...] = ("red_idcard", "student_id")
    wheelchair_classes: tuple[str, ...] = ("wheelchair",)
    person_classes: tuple[str, ...] = ("person",)

    # Filter out degenerate oversized false-positive boxes on ID/badge models
    # (e.g., full-frame doorway boxes covering > 45% of the image).
    max_id_area_ratio: float = float(os.environ.get("SLG_MAX_ID_AREA_RATIO", "0.45"))

    # Inference performance
    imgsz: int = int(os.environ.get("SLG_IMGSZ", "416"))
    student_id_imgsz: int = int(os.environ.get("SLG_STUDENT_ID_IMGSZ", "416"))
    person_imgsz: int = int(os.environ.get("SLG_PERSON_IMGSZ", "320"))
    inference_frame_skip: int = int(os.environ.get("SLG_FRAME_SKIP", "2"))
    student_id_frame_skip: int = int(os.environ.get("SLG_STUDENT_ID_SKIP", "1"))


@dataclass(frozen=True)
class RulesConfig:
    """Wheelchair exemption, temporal smoothing, and event logging rules."""

    wheelchair_overlap: float = float(os.environ.get("SLG_WHEELCHAIR_OVERLAP", "0.3"))
    wheelchair_expand_up: float = float(os.environ.get("SLG_WHEELCHAIR_EXPAND_UP", "0.6"))

    # Temporal smoothing: K of last M inference cycles must detect a non-exempt solo student
    smoothing_k: int = int(os.environ.get("SLG_SMOOTHING_K", "2"))
    smoothing_m: int = int(os.environ.get("SLG_SMOOTHING_M", "4"))
    hold_seconds: float = float(os.environ.get("SLG_HOLD_SECONDS", "2.0"))

    # Cooldown between logged database events of the same category
    event_cooldown_seconds: float = float(os.environ.get("SLG_EVENT_COOLDOWN", "5.0"))

    # Disabled-by-default hardware relay hook
    enable_relay_hook: bool = os.environ.get("SLG_ENABLE_RELAY_HOOK", "false").lower() == "true"


MODEL_CONFIG = ModelConfig()
RULES_CONFIG = RulesConfig()
