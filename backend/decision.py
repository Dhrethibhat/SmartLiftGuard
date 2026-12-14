def check_access(
    id_type=None,
    uniform_detected=False,
    wheelchair_detected=False,
    authorized_person_accompanying=False
):

    # Wheelchair detection: allow
    if wheelchair_detected:
        return "ALLOWED", "NO SIREN"

    # Lecturer with blue ID
    if id_type == "lecturer":
        return "ALLOWED", "NO SIREN"

    # HOD / Principal / Dean with special badge
    if id_type == "white_badge":
        return "ALLOWED", "NO SIREN"

    # Authorized lecturer or HOD accompanying students/guests
    if authorized_person_accompanying:
        return "ALLOWED", "NO SIREN"

    # Student with red ID
    if id_type == "student":
        return "NOT ALLOWED", "SIREN"

    # No ID detected, whether uniform is detected or not
    if id_type is None:
        return "NOT ALLOWED", "SIREN"

    # Unknown ID classification
    return "REVIEW REQUIRED", "NO SIREN"