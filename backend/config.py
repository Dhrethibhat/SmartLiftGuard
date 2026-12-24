"""Centralized configuration for SmartLiftGuard (student-only mode with wheelchair exemption)."""

from dataclasses import dataclass
import os


BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR: str = os.path.join(BASE_DIR, "models")
DB_PATH: str = os.path.join(BASE_DIR, "database", "smartlift.db")
UPLOAD_DIR: str = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR: str = os.path.join(BASE_DIR, "processed_videos")


@dataclass(frozen=True)
class ModelConfig:
    """Model paths, class mappings, and inference settings."""

    # Set COMBINED_STUDENT_MODEL_PATH (e.g. "student_combined.pt") to swap
    # uniform.pt + student_id.pt for a single 2-class model via config only.
    combined_student_model: str = os.environ.get("SLG_COMBINED_MODEL", "")
    uniform_model: str = os.environ.get("SLG_UNIFORM_MODEL", "uniform.pt")
    student_id_model: str = os.environ.get("SLG_STUDENT_ID_MODEL", "student_id.pt")
    wheelchair_model: str = os.environ.get("SLG_WHEELCHAIR_MODEL", "wheelchair.pt")

    # Optional ONNX / OpenVINO export usage on CPU (auto-falls back to .pt)
    use_optimized_cpu_weights: bool = (
        os.environ.get("SLG_USE_OPTIMIZED_CPU", "false").lower() == "true"
    )
    optimized_format: str = os.environ.get("SLG_OPTIMIZED_FORMAT", "openvino")  # "openvino" or "onnx"

    # Per-model confidence thresholds
    uniform_conf: float = float(os.environ.get("SLG_UNIFORM_CONF", "0.5"))
    student_id_conf: float = float(os.environ.get("SLG_STUDENT_ID_CONF", "0.5"))
    wheelchair_conf: float = float(os.environ.get("SLG_WHEELCHAIR_CONF", "0.5"))

    # Accepted class names (lowercase)
    uniform_classes: tuple[str, ...] = ("first_year", "second_year", "third_year", "student_uniform")
    student_id_classes: tuple[str, ...] = ("red_idcard", "student_id")
    wheelchair_classes: tuple[str, ...] = ("wheelchair",)

    # Inference performance
    imgsz: int = int(os.environ.get("SLG_IMGSZ", "416"))
    inference_frame_skip: int = int(os.environ.get("SLG_FRAME_SKIP", "2"))
    student_id_frame_skip: int = int(os.environ.get("SLG_STUDENT_ID_SKIP", "3"))


@dataclass(frozen=True)
class RulesConfig:
    """Wheelchair exemption, temporal smoothing, and event logging rules."""

    wheelchair_overlap: float = float(os.environ.get("SLG_WHEELCHAIR_OVERLAP", "0.3"))
    wheelchair_expand_up: float = float(os.environ.get("SLG_WHEELCHAIR_EXPAND_UP", "0.6"))

    # Temporal smoothing: K of last M inference cycles must detect a non-exempt student
    smoothing_k: int = int(os.environ.get("SLG_SMOOTHING_K", "2"))
    smoothing_m: int = int(os.environ.get("SLG_SMOOTHING_M", "4"))
    hold_seconds: float = float(os.environ.get("SLG_HOLD_SECONDS", "2.0"))

    # Cooldown between logged database events
    event_cooldown_seconds: float = float(os.environ.get("SLG_EVENT_COOLDOWN", "5.0"))

    # Disabled-by-default hardware relay hook
    enable_relay_hook: bool = os.environ.get("SLG_ENABLE_RELAY_HOOK", "false").lower() == "true"


MODEL_CONFIG = ModelConfig()
RULES_CONFIG = RulesConfig()
