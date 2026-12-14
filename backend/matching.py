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
        detection for detection in detections
        if detection["model"] == "person"
    ]

    other_detections = [
        detection for detection in detections
        if detection["model"] != "person"
    ]

    matched_people = []

    for person in people:

        person_box = person["box"]

        person_data = {
            "track_id": person["track_id"],
            "person_box": person_box,
            "student_id": False,
            "lecturer_id": False,
            "badge": False,
            "uniform": False,
            "third_year": False,
            "wheelchair": False,
            "matched_detections": []
        }

        for detection in other_detections:

            model_name = detection["model"]
            object_box = detection["box"]

            overlap = calculate_overlap(
                person_box,
                object_box
            )

            # ID cards and uniforms should substantially
            # overlap the corresponding person's bounding box.
            if model_name in [
                "student_id",
                "lecturer_id",
                "badge",
                "uniform",
                "third_year"
            ]:

                matched = overlap >= 0.5

            elif model_name == "wheelchair":

                matched = overlap >= 0.1

            else:
                matched = False

            if matched:

                person_data[model_name] = True

                person_data["matched_detections"].append(
                    detection
                )

        matched_people.append(person_data)

    return matched_people