import math
import os
import shutil
import uuid
import cv2

from fastapi import UploadFile, HTTPException
from detection import detect_frame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_videos")

ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]


def save_uploaded_video(file: UploadFile):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file must have a filename."
        )

    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported video format."
        )

    os.makedirs(UPLOAD_DIR, exist_ok=True)

    filename = f"{uuid.uuid4().hex}{extension}"
    file_path = os.path.join(UPLOAD_DIR, filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "message": "Video uploaded successfully!",
        "filename": filename
    }


def process_uploaded_video(filename):

    filename = os.path.basename(filename)

    extension = os.path.splitext(filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported video format.")

    input_path = os.path.join(UPLOAD_DIR, filename)

    if not os.path.isfile(input_path):
        raise FileNotFoundError("Uploaded video not found.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_filename = f"processed_{uuid.uuid4().hex}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    writer = None
    frame_count = 0
    detection_count = 0

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if writer is None:
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]

                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    writer.release()
                    writer = None
                    if os.path.isfile(output_path):
                        os.remove(output_path)
                    raise RuntimeError("Unable to initialize video writer.")

            detections = detect_frame(frame)

            for detection in detections:

                x1, y1, x2, y2 = map(
                    int, detection["box"]
                )

                label = (
                    f'{detection["class_name"]} '
                    f'{detection["confidence"]}'
                )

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
                    0.6,
                    (0, 255, 0),
                    2
                )

            frame_count += 1
            detection_count += len(detections)

            writer.write(frame)

    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        if os.path.isfile(output_path):
            os.remove(output_path)
        raise ValueError("No frames could be read from the video.")

    return {
        "message": "Video processing completed!",
        "processed_video": output_filename,
        "frames_processed": frame_count,
        "detections_found": detection_count
    }