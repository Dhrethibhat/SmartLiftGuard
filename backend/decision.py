def check_access(
    id_type=None,
    uniform_detected=False,
    third_year_detected=False,
    wheelchair_detected=False,
    authorized_person_accompanying=False
):
    # Wheelchair permission
    if wheelchair_detected:
        return "ALLOWED", "NO SIREN"

    # Authorized person or accompanying student
    if id_type in ["lecturer", "white_badge"]:
        return "ALLOWED", "NO SIREN"

    if authorized_person_accompanying:
        return "ALLOWED", "NO SIREN"

    # Student ID is not authorized
    if id_type == "student":
        return "NOT ALLOWED", "SIREN"

    # No ID: uniform does not grant permission
    if id_type is None:
        return "NOT ALLOWED", "SIREN"

    return "NOT ALLOWED", "SIREN"