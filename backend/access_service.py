from decision import check_access
from database import save_detection


def process_access(
    person_category="person",
    id_type=None,
    uniform_detected=False,
    third_year_detected=False,
    wheelchair_detected=False,
    authorized_person_accompanying=False
):
    any_uniform_detected = (
        uniform_detected or third_year_detected
    )

    access_decision, siren_status = check_access(
        id_type=id_type,
        uniform_detected=any_uniform_detected,
        wheelchair_detected=wheelchair_detected,
        authorized_person_accompanying=authorized_person_accompanying
    )

    uniform_status = (
        "DETECTED" if any_uniform_detected else "NOT DETECTED"
    )

    save_detection(
        person_category,
        id_type,
        uniform_status,
        access_decision,
        siren_status
    )

    return {
        "person_category": person_category,
        "id_type": id_type,
        "uniform_detected": uniform_detected,
        "third_year_detected": third_year_detected,
        "wheelchair_detected": wheelchair_detected,
        "authorized_person_accompanying": authorized_person_accompanying,
        "access_decision": access_decision,
        "siren_status": siren_status
    }


def process_matched_person(
    person_data,
    authorized_person_accompanying=False
):
    id_type = None

    if person_data.get("lecturer_id"):
        id_type = "lecturer"

    elif person_data.get("badge"):
        id_type = "white_badge"

    elif person_data.get("student_id"):
        id_type = "student"

    return process_access(
        person_category="person",
        id_type=id_type,
        uniform_detected=person_data.get("uniform", False),
        third_year_detected=person_data.get("third_year", False),
        wheelchair_detected=person_data.get("wheelchair", False),
        authorized_person_accompanying=authorized_person_accompanying
    )