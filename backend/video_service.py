import math
import os
import shutil
import uuid
import cv2
import subprocess

from fastapi import UploadFile, HTTPException

from detection import detect_frame
from matching import match_detections_to_people
from access_service import process_access


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "processed_videos")

ALLOWED_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv"]


LABEL_NAMES = {
    "person": "Person",
    "lecturer": "Lecturer ID",
    "red_idcard": "Student ID",
    "unlabeled": "Unrecognized ID",
    "batch": "Badge",
    "hod_badge": "HOD Badge",
    "first_year": "1st Year Uniform",
    "second_year": "2nd Year Uniform",
    "third_year": "3rd Year Uniform",
    "wheelchair": "Wheelchair",
    "crutches": "Crutches",
    "walking_frame": "Walking Frame",
    "walking_stick": "Walking Stick"
}


def find_ffmpeg():

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path:
        return ffmpeg_path

    local_app_data = os.environ.get("LOCALAPPDATA", "")

    possible_path = os.path.join(
        local_app_data,
        "Microsoft",
        "WinGet",
        "Packages",
        "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe",
        "ffmpeg-9.1-full_build",
        "bin",
        "ffmpeg.exe"
    )

    if os.path.isfile(possible_path):
        return possible_path

    raise RuntimeError("FFmpeg was not found.")


def save_uploaded_video(file: UploadFile):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Uploaded video must have a filename."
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


def draw_detection_boxes(frame, detections):

    for detection in detections:

        x1, y1, x2, y2 = map(
            int,
            detection["box"]
        )

        class_name = detection["class_name"]
        confidence = detection["confidence"]

        display_name = LABEL_NAMES.get(
            class_name.lower(),
            class_name.replace("_", " ").title()
        )

        label = f"{display_name} | {confidence:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        # Draw bounding box.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 200, 100),
            2
        )

        # Calculate label dimensions.
        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        label_y = max(y1, text_height + 12)

        # Draw label background.
        cv2.rectangle(
            frame,
            (x1, label_y - text_height - 10),
            (x1 + text_width + 10, label_y + baseline),
            (0, 200, 100),
            -1
        )

        # Draw readable text.
        cv2.putText(
            frame,
            label,
            (x1 + 5, label_y - 5),
            font,
            font_scale,
            (255, 255, 255),
            thickness
        )

    return frame


def process_uploaded_video(filename):

    filename = os.path.basename(filename)

    extension = os.path.splitext(filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported video format.")

    input_path = os.path.join(UPLOAD_DIR, filename)

    if not os.path.isfile(input_path):
        raise FileNotFoundError("Uploaded video not found.")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    temporary_filename = f"temp_{uuid.uuid4().hex}.avi"

    temporary_path = os.path.join(
        OUTPUT_DIR,
        temporary_filename
    )

    output_filename = f"processed_{uuid.uuid4().hex}.mp4"

    output_path = os.path.join(
        OUTPUT_DIR,
        output_filename
    )

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or math.isnan(fps) or fps <= 0:
        fps = 25

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None

    frame_count = 0
    detection_count = 0

    person_records = {}

    try:

        # =====================================
        # VIDEO FRAME PROCESSING
        # =====================================

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if writer is None:

                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]

                writer = cv2.VideoWriter(
                    temporary_path,
                    cv2.VideoWriter_fourcc(*"MJPG"),
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise RuntimeError(
                        "Unable to initialize video writer."
                    )

            # STEP 1: YOLO detection.

            detections = detect_frame(frame)

            detection_count += len(detections)

            # STEP 2: Match detections to people.

            matched_people = match_detections_to_people(
                detections
            )

            # STEP 3: Collect information per person.

            for index, person in enumerate(matched_people):

                track_id = person.get("track_id")

                if track_id is None:
                    record_key = f"unknown_{frame_count}_{index}"
                else:
                    record_key = str(track_id)

                if record_key not in person_records:

                    person_records[record_key] = {
                        "track_id": track_id,
                        "lecturer_id": False,
                        "badge": False,
                        "student_id": False,
                        "uniform": False,
                        "third_year": False,
                        "wheelchair": False
                    }

                record = person_records[record_key]

                # Lecturer has first priority.
                if record["lecturer_id"]:
                    continue

                if person.get("lecturer_id", False):
                    record["lecturer_id"] = True
                    continue

                # Authorized badge has second priority.
                if record["badge"]:
                    continue

                if person.get("badge", False):
                    record["badge"] = True
                    continue

                # Check remaining detections only if
                # lecturer ID and badge were not detected.

                for key in [
                    "student_id",
                    "uniform",
                    "third_year",
                    "wheelchair"
                ]:

                    record[key] = (
                        record[key] or person.get(key, False)
                    )

            # STEP 4: Draw professional detection boxes.

            frame = draw_detection_boxes(
                frame,
                detections
            )

            frame_count += 1

            writer.write(frame)

    finally:

        cap.release()

        if writer is not None:
            writer.release()

    if frame_count == 0:

        if os.path.isfile(temporary_path):
            os.remove(temporary_path)

        raise ValueError("No frames could be read.")

    # =====================================
    # ACCESS DECISIONS
    # =====================================

    access_results = []

    for record in person_records.values():

        # PRIORITY 1: LECTURER

        if record["lecturer_id"]:

            result = process_access(
                person_category="person",
                id_type="lecturer"
            )

        # PRIORITY 2: AUTHORIZED BADGE

        elif record["badge"]:

            result = process_access(
                person_category="person",
                id_type="white_badge"
            )

        # PRIORITY 3: OTHER PEOPLE

        else:

            id_type = (
                "student" if record["student_id"] else None
            )

            result = process_access(
                person_category="person",
                id_type=id_type,
                uniform_detected=record["uniform"],
                third_year_detected=record["third_year"],
                wheelchair_detected=record["wheelchair"],
                authorized_person_accompanying=False
            )

        result["track_id"] = record["track_id"]

        access_results.append(result)

    # =====================================
    # FFMPEG H.264 CONVERSION
    # =====================================

    try:

        ffmpeg_path = find_ffmpeg()

        command = [
            ffmpeg_path,
            "-y",
            "-i", temporary_path,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            output_path
        ]

        conversion = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if conversion.returncode != 0:

            raise RuntimeError(
                "FFmpeg conversion failed: "
                + conversion.stderr[-2000:]
            )

        if not os.path.isfile(output_path):
            raise RuntimeError(
                "Processed video was not created."
            )

    finally:

        if os.path.isfile(temporary_path):
            os.remove(temporary_path)

    # =====================================
    # FINAL RESPONSE
    # =====================================

    return {
        "message": "Video processing completed!",
        "processed_video": output_filename,
        "frames_processed": frame_count,
        "detections_found": detection_count,
        "persons_processed": len(person_records),
        "access_results": access_results
    }