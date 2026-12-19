from ultralytics import YOLO
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

models = {}
person_model = None

MODEL_FILES = {
    "student_id": "student_id.pt",
    "lecturer_id": "lecturer_id.pt",
    "badge": "badge.pt",
    "uniform": "uniform.pt",
    "third_year": "third_year.pt",
    "wheelchair": "wheelchair.pt"
}


def load_models():

    global person_model

    models.clear()

    try:
        person_model = YOLO("yolov8n.pt")
        print("Person detection model loaded successfully!")

    except Exception as error:
        person_model = None
        print(f"Person model loading error: {error}")

    for name, filename in MODEL_FILES.items():

        model_path = os.path.join(MODEL_DIR, filename)

        if os.path.exists(model_path):

            try:
                models[name] = YOLO(model_path)
                print(f"{name} model loaded successfully!")

            except Exception as error:
                print(f"Error loading {name} model: {error}")

        else:
            print(f"{name} model not added yet.")

    return models

def detect_model(model_name, frame, offset_x=0, offset_y=0, conf=0.5, imgsz=640):

    detections = []

    model = models.get(model_name)

    if model is None:
        return detections

    try:

        results = model.predict(
            source=frame,
            conf=conf,
            imgsz=imgsz,
            verbose=False
)

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                detections.append({
                    "model": model_name,
                    "class_name": class_name,
                    "confidence": round(confidence, 3),
                    "track_id": None,
                    "box": [
                        x1 + offset_x,
                        y1 + offset_y,
                        x2 + offset_x,
                        y2 + offset_y
                    ]
                })

    except Exception as error:
        print(f"Detection error in {model_name}: {error}")

    return detections


def detect_frame(frame):

    all_detections = []

    if frame is None or person_model is None:
        return all_detections

    height, width = frame.shape[:2]

    # STEP 1: Detect and track people.

    try:

        results = person_model.track(
            source=frame,
            conf=0.5,
            classes=[0],
            imgsz=480,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

    except Exception as error:

        print(f"Person tracking error: {error}")
        return all_detections

    people = []

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            track_id = None

            if box.id is not None:
                track_id = int(box.id[0])

            all_detections.append({
                "model": "person",
                "class_name": "person",
                "confidence": round(float(box.conf[0]), 3),
                "track_id": track_id,
                "box": [x1, y1, x2, y2]
            })

            people.append({
                "box": [x1, y1, x2, y2],
                "track_id": track_id
            })

    if not people:
        return all_detections

    # STEP 2: Detect wheelchair in the full frame.

    wheelchair_detections = detect_model(
        "wheelchair",
        frame,
        imgsz=480
    )

    wheelchair_detections = [
        d for d in wheelchair_detections
        if d["class_name"].lower() == "wheelchair"
    ]

    all_detections.extend(wheelchair_detections)

    # Check once if badge model actually supports hod_badge
    badge_model = models.get("badge")
    has_hod_badge_class = (
        badge_model is not None
        and any(
            str(name).lower() == "hod_badge"
            for name in badge_model.names.values()
        )
    )

    # STEP 3: Process each person.

    for person in people:

        x1, y1, x2, y2 = person["box"]

        person_crop = frame[y1:y2, x1:x2]

        if person_crop.size == 0:
            continue

        # Upper-body crop (chest/neck area) for ID cards & badges
        upper_y2 = y1 + max(1, int((y2 - y1) * 0.72))
        upper_crop = frame[y1:upper_y2, x1:x2]
        if upper_crop.size == 0:
            upper_crop = person_crop

        # STEP 4: Lecturer ID has first priority.

        lecturer_detections = detect_model(
            "lecturer_id",
            upper_crop,
            x1,
            y1,
            conf=0.55,
            imgsz=480
        )

        lecturer_detections = [
            d for d in lecturer_detections
            if d["class_name"].lower() == "lecturer"
        ]

        all_detections.extend(lecturer_detections)

        if lecturer_detections:
            continue

        # STEP 5: HOD badge has second priority.
        # Generic 'batch' detections are NOT authorized.
        # Only a specifically trained hod_badge class counts.

        if has_hod_badge_class:
            badge_detections = detect_model(
                "badge",
                upper_crop,
                x1,
                y1,
                conf=0.55,
                imgsz=480
            )

            badge_detections = [
                d for d in badge_detections
                if d["class_name"].lower() == "hod_badge"
            ]

            all_detections.extend(badge_detections)

            if badge_detections:
                continue

        # STEP 6: Check Student ID.

        student_id_detections = detect_model(
            "student_id",
            upper_crop,
            x1,
            y1,
            imgsz=480
        )

        student_id_detections = [
            d for d in student_id_detections
            if d["class_name"].lower() == "red_idcard"
        ]

        all_detections.extend(student_id_detections)

        # STEP 7: Check uniforms.

        uniform_detections = detect_model(
            "uniform",
            person_crop,
            x1,
            y1,
            imgsz=320
        )

        all_detections.extend(uniform_detections)

        third_year_detections = detect_model(
            "third_year",
            person_crop,
            x1,
            y1,
            imgsz=320
        )

        all_detections.extend(third_year_detections)

    return all_detections