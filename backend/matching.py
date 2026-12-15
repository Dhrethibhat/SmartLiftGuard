def calculate_overlap(person_box, object_box):

    px1, py1, px2, py2 = person_box
    ox1, oy1, ox2, oy2 = object_box

    intersection_width = max(
        0, min(px2, ox2) - max(px1, ox1)
    )

    intersection_height = max(
        0, min(py2, oy2) - max(py1, oy1)
    )

    intersection_area = (
        intersection_width * intersection_height
    )

    object_area = max(
        1, (ox2 - ox1) * (oy2 - oy1)
    )

    return intersection_area / object_area


def match_detections_to_people(detections):

    people = [
        d for d in detections
        if d["model"] == "person"
    ]

    other_detections = [
        d for d in detections
        if d["model"] != "person"
    ]

    matched_people = []

    for person in people:

        person_box = person["box"]

        person_data = {
            "track_id": person.get("track_id"),
            "person_box": person_box,
            "student_id": False,
            "lecturer_id": False,
            "badge": False,
            "uniform": False,
            "third_year": False,
            "wheelchair": False,
            "matched_detections": [],
            "authorized": False,
            "authorized_person_accompanying": False
        }

        for detection in other_detections:

            model_name = detection["model"]
            class_name = detection["class_name"].lower()

            overlap = calculate_overlap(
                person_box,
                detection["box"]
            )

            # Matching thresholds
            if model_name in [
                "student_id",
                "lecturer_id",
                "badge"
            ]:
                matched = overlap >= 0.2

            elif model_name in [
                "uniform",
                "third_year"
            ]:
                matched = overlap >= 0.5

            elif model_name == "wheelchair":
                matched = overlap >= 0.1

            else:
                matched = False

            if not matched:
                continue

            # Validate model classes.

            if model_name == "lecturer_id":

                if class_name != "lecturer":
                    continue

            elif model_name == "student_id":

                if class_name != "red_idcard":
                    continue

            elif model_name == "badge":

                if class_name != "hod_badge":
                    continue

            person_data[model_name] = True

            person_data["matched_detections"].append(
                detection
            )

        # Lecturer or authorized HOD badge.
        if (
            person_data["lecturer_id"]
            or person_data["badge"]
        ):
            person_data["authorized"] = True

        matched_people.append(person_data)

    return matched_people


def apply_group_permission(matched_people):

    # Do not automatically authorize other people.
    for person in matched_people:

        person["authorized_person_accompanying"] = False

    return matched_people