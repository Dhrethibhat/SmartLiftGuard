import cv2
import time

from detection import detect_frame
from matching import match_detections_to_people
from access_service import process_matched_person
from decision import check_access

camera = None

# Prevent repeated database entries for the same person
last_saved = {}
SAVE_INTERVAL = 5


def generate_camera_frames():

    global camera

    if camera is not None:
        camera.release()
        camera = None

    cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to access webcam.")

    camera = cap

    frame_count = 0
    cached_detections = []
    cached_people = []

    try:

        while camera is cap and cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            frame_count += 1

            if frame_count % 3 == 0:

                cached_detections = detect_frame(frame)

                cached_people = match_detections_to_people(
                    cached_detections
                )

                current_time = time.time()

                for person in cached_people:

                    track_id = person.get("track_id")

                    if track_id is None:
                        track_id = str(person["person_box"])

                    if (
                        track_id not in last_saved
                        or current_time - last_saved[track_id] >= SAVE_INTERVAL
                    ):

                        result = process_matched_person(person)

                        person["access_result"] = result

                        last_saved[track_id] = current_time

                    else:

                        id_type = None

                        if person.get("lecturer_id"):
                            id_type = "lecturer"

                        elif person.get("badge"):
                            id_type = "white_badge"

                        elif person.get("student_id"):
                            id_type = "student"

                        access, siren = check_access(
                            id_type=id_type,
                            uniform_detected=(
                                person.get("uniform", False)
                                or person.get("third_year", False)
                            ),
                            wheelchair_detected=person.get(
                                "wheelchair", False
                            ),
                            authorized_person_accompanying=False
                        )

                        person["access_result"] = {
                            "access_decision": access,
                            "siren_status": siren
                        }

            # Draw detection boxes
            for detection in cached_detections:

                x1, y1, x2, y2 = map(
                    int, detection["box"]
                )

                label = detection["class_name"]
                if detection["model"] == "person":
                    label += f" ID: {detection['track_id']}"

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

            # Display access decisions
            for person in cached_people:

                result = person.get("access_result", {})

                access = result.get(
                    "access_decision", "REVIEW REQUIRED"
                )

                siren = result.get(
                    "siren_status", "NO SIREN"
                )

                x1, y1, x2, y2 = map(
                    int, person["person_box"]
                )

                label = f"{access} - {siren}"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 25, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

            success, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 70]
            )

            if not success:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

    finally:

        cap.release()
        if camera is cap:
            camera = None


def stop_camera():

    global camera

    if camera is not None:
        camera.release()
        camera = None

    print("Camera stopped.")