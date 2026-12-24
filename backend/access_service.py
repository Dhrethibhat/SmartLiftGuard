"""Temporal smoothing, cooldown-gated event logging, and access evaluation."""

from collections import deque
import time
from typing import Any, Callable, Deque, Optional

from config import RULES_CONFIG
from database import save_event
from decision import (
    BANNER_BLOCKED,
    BANNER_OPEN,
    BANNER_WHEELCHAIR,
    STATE_ALLOWED,
    STATE_NOT_ALLOWED,
    check_access,
    evaluate_access_state,
    on_state_change,
)


class StateSmoother:
    """Smooths frame-level detections into stable lift-monitoring states and events."""

    def __init__(
        self,
        k: int = RULES_CONFIG.smoothing_k,
        m: int = RULES_CONFIG.smoothing_m,
        hold_seconds: float = RULES_CONFIG.hold_seconds,
        cooldown_seconds: float = RULES_CONFIG.event_cooldown_seconds,
        time_fn: Callable[[], float] = time.monotonic,
        event_logger: Optional[Callable[..., Any]] = save_event,
    ) -> None:
        self.k = max(1, k)
        self.m = max(self.k, m)
        self.hold_seconds = max(0.0, hold_seconds)
        self.cooldown_seconds = max(0.0, cooldown_seconds)
        self._time_fn = time_fn
        self._event_logger = event_logger

        self._history: Deque[bool] = deque(maxlen=self.m)
        self.state: str = STATE_ALLOWED
        self._last_confirmed_block_at: Optional[float] = None
        self._last_logged_at: dict[str, float] = {}

    def update(
        self,
        detection_result: dict[str, Any],
        source: str = "live",
        timestamp: Optional[str] = None,
    ) -> dict[str, Any]:
        """Ingest one inference result and return smoothed state, banner, and logged event."""
        now = self._time_fn()
        students = detection_result.get("students", [])
        non_exempt = [s for s in students if not s.get("exempt", False)]
        exempt = [s for s in students if s.get("exempt", False)]

        has_non_exempt = len(non_exempt) > 0
        self._history.append(has_non_exempt)

        confirmed_block = has_non_exempt and sum(1 for flag in self._history if flag) >= self.k
        previous_state = self.state

        if confirmed_block:
            self.state = STATE_NOT_ALLOWED
            self._last_confirmed_block_at = now
        elif self.state == STATE_NOT_ALLOWED:
            if has_non_exempt:
                # Reset hold timer while non-exempt student remains visible
                self._last_confirmed_block_at = now
            elif (
                self._last_confirmed_block_at is not None
                and (now - self._last_confirmed_block_at) >= self.hold_seconds
            ):
                self.state = STATE_ALLOWED
                self._history.clear()

        if self.state != previous_state:
            on_state_change(self.state)

        if self.state == STATE_NOT_ALLOWED:
            siren_status = "SIREN"
            banner = BANNER_BLOCKED
        elif len(exempt) > 0:
            siren_status = "NO SIREN"
            banner = BANNER_WHEELCHAIR
        else:
            siren_status = "NO SIREN"
            banner = BANNER_OPEN

        logged_event: Optional[dict[str, Any]] = None

        # Log one row per confirmed event (respecting cooldown)
        if self.state == STATE_NOT_ALLOWED and non_exempt:
            top = max(non_exempt, key=lambda s: s.get("confidence", 0.0))
            logged_event = self._maybe_log_event(
                key="alert",
                detected_class=str(top.get("class_name", "student")),
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=0,
                now=now,
                timestamp=timestamp,
            )
        elif self.state == STATE_ALLOWED and exempt:
            top = max(exempt, key=lambda s: s.get("confidence", 0.0))
            logged_event = self._maybe_log_event(
                key="exempt",
                detected_class=str(top.get("class_name", "student")),
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=1,
                now=now,
                timestamp=timestamp,
            )

        return {
            "state": self.state,
            "siren_status": siren_status,
            "banner": banner,
            "non_exempt_count": len(non_exempt),
            "exempt_count": len(exempt),
            "logged_event": logged_event,
        }

    def _maybe_log_event(
        self,
        key: str,
        detected_class: str,
        confidence: float,
        source: str,
        exempt: int,
        now: float,
        timestamp: Optional[str],
    ) -> Optional[dict[str, Any]]:
        """Log event only if cooldown has elapsed since the previous event of the same key."""
        last_t = self._last_logged_at.get(key)
        if last_t is not None and (now - last_t) < self.cooldown_seconds:
            return None

        self._last_logged_at[key] = now
        if self._event_logger is not None:
            self._event_logger(
                detected_class=detected_class,
                confidence=confidence,
                source=source,
                exempt=exempt,
                timestamp=timestamp,
            )
        return {
            "class": detected_class,
            "confidence": round(confidence, 3),
            "source": source,
            "exempt": exempt,
        }


def process_access(
    student_detected: bool = False,
    wheelchair_detected: bool = False,
    detected_class: str = "student",
    confidence: float = 1.0,
    source: str = "api",
) -> dict[str, Any]:
    """Evaluate and log a single manual access-check event."""
    access_decision, siren_status = check_access(
        student_detected=student_detected,
        wheelchair_detected=wheelchair_detected,
    )
    exempt = 1 if (student_detected and wheelchair_detected) else 0
    if student_detected:
        save_event(
            detected_class=detected_class,
            confidence=confidence,
            source=source,
            exempt=exempt,
        )
    _, _, banner = evaluate_access_state(
        has_non_exempt_student=(student_detected and not wheelchair_detected),
        has_exempt_student=(student_detected and wheelchair_detected),
    )
    return {
        "student_detected": student_detected,
        "wheelchair_detected": wheelchair_detected,
        "exempt": exempt,
        "access_decision": access_decision,
        "siren_status": siren_status,
        "banner": banner,
    }
