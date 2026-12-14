from ultralytics import YOLO
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

models = {}

# Separate model for tracking people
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

    # Load person detection model
    try:
        person_model = YOLO("yolov8n.pt")
        print("Person detection model loaded successfully!")

    except Exception as error:
        person_model = None
        print(f"Person model loading error: {error}")

    # Load other trained models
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


def detect_frame(frame):

    all_detections = []

    if frame is None:
        return all_detections

    # 1. Detect and track people
    person_detected = False

    if person_model is not None:

        try:
            results = person_model.track(
                source=frame,
                conf=0.5,
                classes=[0],
                persist=True,
                tracker="bytetrack.yaml",
                verbose=False
            )

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    track_id = None

                    if box.id is not None:
                        track_id = int(box.id[0])

                    person_detected = True
                    all_detections.append({
                        "model": "person",
                        "class_name": "person",
                        "confidence": round(float(box.conf[0]), 3),
                        "track_id": track_id,
                        "box": box.xyxy[0].tolist()
                    })

        except Exception as error:
            print(f"Person tracking error: {error}")

    # Skip attribute models when person detection is active and no person is present
    if person_model is not None and not person_detected:
        return all_detections

    # 2. Detect IDs, badges, uniforms and wheelchairs
    for model_name, model in models.items():

        try:
            results = model.predict(
                source=frame,
                conf=0.5,
                verbose=False
            )

            for result in results:

                if result.boxes is None:
                    continue

                for box in result.boxes:

                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    class_name = model.names[class_id]

                    all_detections.append({
                        "model": model_name,
                        "class_name": class_name,
                        "confidence": round(confidence, 3),
                        "track_id": None,
                        "box": box.xyxy[0].tolist()
                    })

        except Exception as error:
            print(f"Detection error in {model_name}: {error}")

    return all_detections