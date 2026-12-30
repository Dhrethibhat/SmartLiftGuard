"""Temporal smoothing, cooldown-gated event logging, and ID-based access evaluation."""

from collections import deque
import time
from typing import Any, Callable, Deque, Optional

from config import RULES_CONFIG
from database import save_event
from decision import (
    BANNER_BADGE,
    BANNER_BLOCKED,
    BANNER_LECTURER,
    BANNER_NO_ID,
    BANNER_OPEN,
    BANNER_WHEELCHAIR,
    BANNER_WITH_BADGE,
    BANNER_WITH_LECTURER,
    STATE_ALLOWED,
    STATE_NOT_ALLOWED,
    check_access,
    evaluate_access_state,
    on_state_change,
)


class StateSmoother:
    """Smooths frame-level ID detections into stable lift-monitoring states and events."""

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
        self._auth_history: Deque[bool] = deque(maxlen=self.m)
        self._exempt_history: Deque[bool] = deque(maxlen=self.m)
        self.state: str = STATE_ALLOWED
        self._last_confirmed_block_at: Optional[float] = None
        self._last_logged_at: dict[str, float] = {}

    def update(
        self,
        detection_result: dict[str, Any],
        source: str = "live",
        timestamp: Optional[str] = None,
    ) -> dict[str, Any]:
        """Ingest one inference result and return smoothed state, banner, and logged events."""
        now = self._time_fn()
        lecturers = detection_result.get("lecturers", [])
        badges = detection_result.get("badges", [])
        students = detection_result.get("students", [])
        no_id_persons = detection_result.get("no_id_persons", [])

        has_lecturer = len(lecturers) > 0
        has_badge = len(badges) > 0
        has_authorized = has_lecturer or has_badge

        accompanied = [s for s in students if s.get("accompanied", False) or has_authorized]
        exempt_students = [s for s in students if not has_authorized and s.get("exempt", False)]
        non_exempt_students = [s for s in students if not has_authorized and not s.get("exempt", False)]
        exempt_no_id = [p for p in no_id_persons if not has_authorized and p.get("exempt", False)]
        denied_no_id = [p for p in no_id_persons if not has_authorized and not p.get("exempt", False)]

        has_denied = len(non_exempt_students) > 0 or len(denied_no_id) > 0
        has_exempt = len(exempt_students) > 0 or len(exempt_no_id) > 0
        student_checked = detection_result.get("student_checked", True)
        previous_state = self.state

        self._auth_history.append(has_authorized)
        self._exempt_history.append(has_exempt)

        confirmed_auth = has_authorized and sum(1 for flag in self._auth_history if flag) >= self.k
        confirmed_exempt = has_exempt and sum(1 for flag in self._exempt_history if flag) >= self.k

        if confirmed_auth:
            # Confirmed Lecturer/Badge immediately grants entry (even with students!)
            self.state = STATE_ALLOWED
            self._history.clear()
            self._last_confirmed_block_at = None
        else:
            if student_checked and not has_authorized:
                self._history.append(has_denied)

            confirmed_block = (
                has_denied
                and not has_authorized
                and sum(1 for flag in self._history if flag) >= self.k
            )
            if confirmed_block:
                self.state = STATE_NOT_ALLOWED
                self._last_confirmed_block_at = now
            elif self.state == STATE_NOT_ALLOWED:
                if has_denied:
                    self._last_confirmed_block_at = now
                elif (
                    self._last_confirmed_block_at is not None
                    and (now - self._last_confirmed_block_at) >= self.hold_seconds
                ):
                    self.state = STATE_ALLOWED
                    self._history.clear()

        if self.state != previous_state:
            on_state_change(self.state)

        # Determine banner & siren
        if self.state == STATE_NOT_ALLOWED:
            siren_status = "SIREN"
            banner = BANNER_BLOCKED if non_exempt_students or (not denied_no_id) else BANNER_NO_ID
        elif confirmed_auth and has_lecturer:
            siren_status = "NO SIREN"
            banner = BANNER_WITH_LECTURER if students else BANNER_LECTURER
        elif confirmed_auth and has_badge:
            siren_status = "NO SIREN"
            banner = BANNER_WITH_BADGE if students else BANNER_BADGE
        elif confirmed_exempt:
            siren_status = "NO SIREN"
            banner = BANNER_WHEELCHAIR
        else:
            siren_status = "NO SIREN"
            banner = BANNER_OPEN

        # Log cooldown-gated events (only after K-of-M confirmation!)
        logged_events: list[dict[str, Any]] = []

        if confirmed_auth and has_lecturer:
            top = max(lecturers, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="lecturer_id",
                detected_class="lecturer_id",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=0,
                access_decision=STATE_ALLOWED,
                siren_status="NO SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)

        elif confirmed_auth and has_badge:
            top = max(badges, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="badge_id",
                detected_class="badge_id",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=0,
                access_decision=STATE_ALLOWED,
                siren_status="NO SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)

        if confirmed_auth and accompanied:
            top = max(accompanied, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="student_accompanied",
                detected_class="student_accompanied",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=0,
                access_decision=STATE_ALLOWED,
                siren_status="NO SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)
        elif self.state == STATE_NOT_ALLOWED and non_exempt_students:
            top = max(non_exempt_students, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="student_denied",
                detected_class="student_id",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=0,
                access_decision=STATE_NOT_ALLOWED,
                siren_status="SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)
        elif self.state == STATE_NOT_ALLOWED and denied_no_id:
            top = max(denied_no_id, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="no_id_denied",
                detected_class="no_id",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=0,
                access_decision=STATE_NOT_ALLOWED,
                siren_status="SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)
        elif self.state == STATE_ALLOWED and confirmed_exempt and exempt_students:
            top = max(exempt_students, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="student_exempt",
                detected_class="student_id",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=1,
                access_decision=STATE_ALLOWED,
                siren_status="NO SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)
        elif self.state == STATE_ALLOWED and confirmed_exempt and exempt_no_id:
            top = max(exempt_no_id, key=lambda d: d.get("confidence", 0.0))
            ev = self._maybe_log_event(
                key="no_id_exempt",
                detected_class="no_id",
                confidence=float(top.get("confidence", 0.0)),
                source=source,
                exempt=1,
                access_decision=STATE_ALLOWED,
                siren_status="NO SIREN",
                now=now,
                timestamp=timestamp,
            )
            if ev:
                logged_events.append(ev)

        return {
            "state": self.state,
            "siren_status": siren_status,
            "banner": banner,
            "lecturer_count": len(lecturers),
            "badge_count": len(badges),
            "student_count": len(students),
            "no_id_count": len(denied_no_id),
            "non_exempt_count": len(non_exempt_students),
            "exempt_count": len(exempt_students) + len(exempt_no_id),
            "accompanied_count": len(accompanied),
            "wheelchair_count": len(detection_result.get("wheelchairs", [])),
            "logged_event": logged_events[0] if logged_events else None,
            "logged_events": logged_events,
        }

    def _maybe_log_event(
        self,
        key: str,
        detected_class: str,
        confidence: float,
        source: str,
        exempt: int,
        access_decision: str,
        siren_status: str,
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
                access_decision=access_decision,
                siren_status=siren_status,
                timestamp=timestamp,
            )
        return {
            "class": detected_class,
            "confidence": round(confidence, 3),
            "source": source,
            "exempt": exempt,
            "access_decision": access_decision,
            "siren_status": siren_status,
        }


def process_access(
    lecturer_detected: bool = False,
    badge_detected: bool = False,
    student_detected: bool = False,
    no_id_detected: bool = False,
    wheelchair_detected: bool = False,
    confidence: float = 1.0,
    source: str = "api",
) -> dict[str, Any]:
    """Evaluate and log a manual access-check event."""
    access_decision, siren_status = check_access(
        lecturer_detected=lecturer_detected,
        badge_detected=badge_detected,
        student_detected=student_detected,
        no_id_detected=no_id_detected,
        wheelchair_detected=wheelchair_detected,
    )
    has_auth = lecturer_detected or badge_detected
    exempt = 1 if ((student_detected or no_id_detected) and wheelchair_detected and not has_auth) else 0

    if lecturer_detected:
        detected_class = "lecturer_id"
    elif badge_detected:
        detected_class = "badge_id"
    elif student_detected and has_auth:
        detected_class = "student_accompanied"
    elif student_detected:
        detected_class = "student_id"
    elif no_id_detected:
        detected_class = "no_id"
    else:
        detected_class = None

    if detected_class is not None:
        save_event(
            detected_class=detected_class,
            confidence=confidence,
            source=source,
            exempt=exempt,
            access_decision=access_decision,
            siren_status=siren_status,
        )

    _, _, banner = evaluate_access_state(
        lecturer_count=1 if lecturer_detected else 0,
        badge_count=1 if badge_detected else 0,
        non_exempt_student_count=1 if (student_detected and not has_auth and not wheelchair_detected) else 0,
        exempt_student_count=1 if (student_detected and not has_auth and wheelchair_detected) else 0,
        no_id_count=1 if (no_id_detected and not student_detected and not has_auth and not wheelchair_detected) else 0,
        exempt_no_id_count=1 if (no_id_detected and not student_detected and not has_auth and wheelchair_detected) else 0,
    )
    return {
        "lecturer_detected": lecturer_detected,
        "badge_detected": badge_detected,
        "student_detected": student_detected,
        "no_id_detected": no_id_detected,
        "wheelchair_detected": wheelchair_detected,
        "exempt": exempt,
        "access_decision": access_decision,
        "siren_status": siren_status,
        "banner": banner,
    }
