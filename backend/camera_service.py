import cv2
import threading
import time

from detection import detect_frame
from matching import match_detections_to_people
from access_service import process_matched_person
from decision import check_access

camera = None

# Prevent repeated database entries for the same person
last_saved = {}
SAVE_INTERVAL = 5

live_status = {
    "active": False,
    "people": [],
    "overall_decision": "STANDBY",
    "siren_status": "NO SIREN"
}


def get_live_status():
    return live_status


def _get_role_label(person):
    if person.get("wheelchair"):
        return "WHEELCHAIR"
    if person.get("lecturer_id"):
        return "LECTURER"
    if person.get("badge"):
        return "HOD / DEAN"
    if person.get("student_id"):
        return "STUDENT"
    if person.get("third_year"):
        return "3RD YEAR STUDENT"
    if person.get("uniform"):
        return "STUDENT (UNIFORM)"
    return "NO ID"


def _draw_label(frame, text, x, y, bg_color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    top_y = max(y - th - 10, 0)
    cv2.rectangle(frame, (x, top_y), (x + tw + 10, top_y + th + baseline + 8), bg_color, -1)
    cv2.putText(frame, text, (x + 5, top_y + th + 4), font, font_scale, (255, 255, 255), thickness)


def generate_camera_frames():

    global camera, live_status

    if camera is not None:
        camera.release()
        camera = None

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to access webcam.")

    camera = cap
    live_status = {
        "active": True,
        "people": [],
        "overall_decision": "MONITORING",
        "siren_status": "NO SIREN"
    }

    state_lock = threading.Lock()
    latest_frame = None
    cached_detections = []
    cached_people = []
    stop_event = threading.Event()

    def detection_worker():
        nonlocal cached_detections, cached_people
        global live_status

        while not stop_event.is_set() and camera is cap:
            with state_lock:
                frame_copy = None if latest_frame is None else latest_frame.copy()

            if frame_copy is None:
                time.sleep(0.02)
                continue

            detections = detect_frame(frame_copy)
            people = match_detections_to_people(detections)
            current_time = time.time()

            for person in people:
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
                        wheelchair_detected=person.get("wheelchair", False),
                        authorized_person_accompanying=False
                    )

                    person["access_result"] = {
                        "id_type": id_type,
                        "uniform_detected": person.get("uniform", False),
                        "third_year_detected": person.get("third_year", False),
                        "wheelchair_detected": person.get("wheelchair", False),
                        "access_decision": access,
                        "siren_status": siren
                    }

            status_people = []
            any_blocked = False
            for person in people:
                res = dict(person.get("access_result", {}))
                res["role"] = _get_role_label(person)
                if res.get("access_decision") != "ALLOWED":
                    any_blocked = True
                status_people.append(res)

            if not status_people:
                overall = "MONITORING"
                siren_overall = "NO SIREN"
            elif any_blocked:
                overall = "NOT PERMITTED"
                siren_overall = "SIREN"
            else:
                overall = "ALLOWED"
                siren_overall = "NO SIREN"

            with state_lock:
                cached_detections = detections
                cached_people = people
                live_status = {
                    "active": True,
                    "people": status_people,
                    "overall_decision": overall,
                    "siren_status": siren_overall
                }

    worker = threading.Thread(target=detection_worker, daemon=True)
    worker.start()

    try:

        while camera is cap and cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            with state_lock:
                latest_frame = frame
                detections_snapshot = list(cached_detections)
                people_snapshot = list(cached_people)
                banner_decision = live_status.get("overall_decision", "MONITORING")

            # Draw non-person attribute boxes (IDs, badges, uniforms, wheelchairs)
            for detection in detections_snapshot:
                if detection["model"] == "person":
                    continue

                x1, y1, x2, y2 = map(int, detection["box"])
                label = f'{detection["class_name"]} {detection["confidence"]:.2f}'
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
                _draw_label(frame, label, x1, max(y1, 68), (200, 140, 0))

            # Draw person boxes with clear ALLOWED / NOT PERMITTED status
            for person in people_snapshot:
                result = person.get("access_result", {})
                access = result.get("access_decision", "NOT ALLOWED")
                role = _get_role_label(person)

                is_allowed = access == "ALLOWED"
                box_color = (0, 200, 80) if is_allowed else (0, 0, 230)
                decision_text = "ALLOWED" if is_allowed else "NOT PERMITTED (SIREN)"

                x1, y1, x2, y2 = map(int, person["person_box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)
                _draw_label(frame, f"{role} | {decision_text}", x1, max(y1, 68), box_color)

            # Top banner on live video
            if banner_decision == "NOT PERMITTED":
                banner_color = (0, 0, 220)
                banner_text = "LIFT ACCESS: NOT PERMITTED - SIREN ON"
            elif banner_decision == "ALLOWED":
                banner_color = (0, 180, 70)
                banner_text = "LIFT ACCESS: ALLOWED"
            else:
                banner_color = (60, 60, 60)
                banner_text = "LIFT GUARD: MONITORING..."

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 36), banner_color, -1)
            cv2.putText(frame, banner_text, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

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

        stop_event.set()
        cap.release()
        if camera is cap:
            camera = None
            live_status["active"] = False
            live_status["overall_decision"] = "STANDBY"


def stop_camera():

    global camera

    if camera is not None:
        camera.release()
        camera = None

    live_status["active"] = False
    live_status["overall_decision"] = "STANDBY"
    print("Camera stopped.")