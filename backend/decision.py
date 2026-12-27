"""Access decision rules for ID-based lift monitoring with wheelchair exemption.

Cases:
  1. Lecturer ID (blue ID) present              -> ALLOWED (even if students are with them)
  2. Badge ID present                           -> ALLOWED (even if students are with them)
  3. Student ID (red/maroon) alone:
     - Overlapping a wheelchair                 -> ALLOWED (wheelchair exemption)
     - Not overlapping a wheelchair             -> NOT ALLOWED (alert/siren)
  4. Person detected with NO ID:
     - Overlapping a wheelchair                 -> ALLOWED (wheelchair exemption)
     - Not overlapping a wheelchair             -> NOT ALLOWED (alert/siren)
  5. Empty frame (no person, no ID)             -> ALLOWED (default open state)
"""

from typing import Tuple

from config import RULES_CONFIG


STATE_ALLOWED = "ALLOWED"
STATE_NOT_ALLOWED = "NOT ALLOWED"

BANNER_OPEN = "ACCESS ALLOWED - LIFT OPEN"
BANNER_LECTURER = "ACCESS ALLOWED - LECTURER ID"
BANNER_BADGE = "ACCESS ALLOWED - BADGE ID"
BANNER_WITH_LECTURER = "ACCESS ALLOWED - STUDENT WITH LECTURER"
BANNER_WITH_BADGE = "ACCESS ALLOWED - STUDENT WITH BADGE"
BANNER_WHEELCHAIR = "ACCESS ALLOWED - WHEELCHAIR USER"
BANNER_BLOCKED = "ACCESS DENIED - STUDENT ID DETECTED"
BANNER_NO_ID = "ACCESS DENIED - NO ID DETECTED"


def on_state_change(state: str) -> None:
    """Optional disabled-by-default stub hook where a hardware relay could be connected later.

    Monitoring/alert aid only: does NOT physically control the lift.
    """
    if not RULES_CONFIG.enable_relay_hook:
        return
    _ = state


def evaluate_access_state(
    lecturer_count: int = 0,
    badge_count: int = 0,
    non_exempt_student_count: int = 0,
    exempt_student_count: int = 0,
    no_id_count: int = 0,
    exempt_no_id_count: int = 0,
) -> Tuple[str, str, str]:
    """Return `(state, siren_status, banner_text)` for the current detections."""
    total_students = non_exempt_student_count + exempt_student_count

    if lecturer_count > 0:
        banner = BANNER_WITH_LECTURER if total_students > 0 else BANNER_LECTURER
        return STATE_ALLOWED, "NO SIREN", banner

    if badge_count > 0:
        banner = BANNER_WITH_BADGE if total_students > 0 else BANNER_BADGE
        return STATE_ALLOWED, "NO SIREN", banner

    if non_exempt_student_count > 0:
        return STATE_NOT_ALLOWED, "SIREN", BANNER_BLOCKED

    if no_id_count > 0:
        return STATE_NOT_ALLOWED, "SIREN", BANNER_NO_ID

    if exempt_student_count > 0 or exempt_no_id_count > 0:
        return STATE_ALLOWED, "NO SIREN", BANNER_WHEELCHAIR

    return STATE_ALLOWED, "NO SIREN", BANNER_OPEN


def check_access(
    lecturer_detected: bool = False,
    badge_detected: bool = False,
    student_detected: bool = False,
    no_id_detected: bool = False,
    wheelchair_detected: bool = False,
) -> Tuple[str, str]:
    """Simple helper returning `(access_decision, siren_status)`."""
    non_exempt_student = 1 if (student_detected and not wheelchair_detected) else 0
    exempt_student = 1 if (student_detected and wheelchair_detected) else 0
    non_exempt_no_id = 1 if (no_id_detected and not student_detected and not wheelchair_detected) else 0
    exempt_no_id = 1 if (no_id_detected and not student_detected and wheelchair_detected) else 0
    state, siren, _ = evaluate_access_state(
        lecturer_count=1 if lecturer_detected else 0,
        badge_count=1 if badge_detected else 0,
        non_exempt_student_count=non_exempt_student,
        exempt_student_count=exempt_student,
        no_id_count=non_exempt_no_id,
        exempt_no_id_count=exempt_no_id,
    )
    return state, siren
