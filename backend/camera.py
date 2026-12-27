"""Standalone OpenCV webcam/video runner for SmartLiftGuard."""

import cv2

from access_service import StateSmoother
from detection import detect_frame, draw_detection_overlays, load_models


def run_video(source: int | str = 0) -> None:
    """Run ID-based detection + wheelchair exemption in an OpenCV window."""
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

            draw_detection_overlays(
                frame,
                result,
                state=smoothed["state"],
                banner=smoothed["banner"],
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
