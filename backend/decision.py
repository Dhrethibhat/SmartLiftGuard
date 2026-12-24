"""Access decision rules for student-only lift monitoring with wheelchair exemption."""

from typing import Tuple

from config import RULES_CONFIG


STATE_ALLOWED = "ALLOWED"
STATE_NOT_ALLOWED = "NOT ALLOWED"

BANNER_OPEN = "ALLOWED - LIFT OPEN"
BANNER_WHEELCHAIR = "ALLOWED - WHEELCHAIR USER"
BANNER_BLOCKED = "STUDENT DETECTED - LIFT ACCESS NOT ALLOWED"


def on_state_change(state: str) -> None:
    """Optional disabled-by-default stub hook where a hardware relay could be connected later.

    Monitoring/alert aid only: does NOT physically control the lift.
    """
    if not RULES_CONFIG.enable_relay_hook:
        return
    # Placeholder for future relay integration (disabled by default)
    _ = state


def evaluate_access_state(
    has_non_exempt_student: bool,
    has_exempt_student: bool = False,
) -> Tuple[str, str, str]:
    """Return `(state, siren_status, banner_text)` for the current detection state."""
    if has_non_exempt_student:
        return STATE_NOT_ALLOWED, "SIREN", BANNER_BLOCKED

    if has_exempt_student:
        return STATE_ALLOWED, "NO SIREN", BANNER_WHEELCHAIR

    return STATE_ALLOWED, "NO SIREN", BANNER_OPEN


def check_access(
    student_detected: bool = False,
    wheelchair_detected: bool = False,
) -> Tuple[str, str]:
    """Simple helper returning `(access_decision, siren_status)`."""
    has_non_exempt = student_detected and not wheelchair_detected
    has_exempt = student_detected and wheelchair_detected
    state, siren, _ = evaluate_access_state(has_non_exempt, has_exempt)
    return state, siren
