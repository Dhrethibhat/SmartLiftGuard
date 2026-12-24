"""Standalone OpenCV webcam/video runner for SmartLiftGuard."""

import cv2

from access_service import StateSmoother
from detection import detect_frame, load_models


def run_video(source: int | str = 0) -> None:
    """Run student-only detection with wheelchair exemption in an OpenCV window."""
    load_models()
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Unable to open camera or video.")
        return

    smoother = StateSmoother()
    frame_index = 0
    print("Smart Lift Guard started. Press Q to stop.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Video processing completed.")
                break

            result = detect_frame(frame, frame_index=frame_index)
            frame_index += 1
            smoothed = smoother.update(result, source="cli")

            for wc in result["wheelchairs"]:
                x1, y1, x2, y2 = map(int, wc["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (230, 140, 0), 2)
                cv2.putText(
                    frame,
                    f"WHEELCHAIR {wc['confidence']:.2f}",
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 140, 0),
                    2,
                )

            for student in result["students"]:
                x1, y1, x2, y2 = map(int, student["box"])
                if student.get("exempt"):
                    color = (230, 140, 0)
                    label = f"EXEMPT {student['confidence']:.2f}"
                else:
                    color = (0, 0, 230)
                    label = f"{student['class_name']} {student['confidence']:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            cv2.putText(
                frame,
                smoothed["banner"],
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 230) if smoothed["state"] == "NOT ALLOWED" else (0, 180, 70),
                2,
            )

            cv2.imshow("Smart Lift Guard", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def run_camera() -> None:
    """Run detection on the default webcam."""
    run_video(0)


def run_recorded_video(video_path: str) -> None:
    """Run detection on a recorded video file."""
    run_video(video_path)
