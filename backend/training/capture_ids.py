"""Capture clean webcam frames for retraining the combined ID YOLOv8n model.

Controls:
  1  - Save frame to raw/student_id/
  2  - Save frame to raw/lecturer_id/
  3  - Save frame to raw/badge_id/
  0  - Save frame to raw/negative/  (empty / no-ID background frames)
  Q  - Quit
"""

import os
import time

import cv2


OUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
KEYS = {
    ord("1"): "student_id",
    ord("2"): "lecturer_id",
    ord("3"): "badge_id",
    ord("0"): "negative",
}


def main() -> None:
    for folder in KEYS.values():
        os.makedirs(os.path.join(OUT_ROOT, folder), exist_ok=True)

    counts = {
        folder: len(os.listdir(os.path.join(OUT_ROOT, folder)))
        for folder in KEYS.values()
    }

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Unable to access webcam.")

    print("Press 1=student_id, 2=lecturer_id, 3=badge_id, 0=negative, Q=quit")
    print(f"Saving images under: {OUT_ROOT}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            preview = frame.copy()
            summary = " | ".join(f"{k}:{counts[k]}" for k in KEYS.values())
            cv2.rectangle(preview, (0, 0), (preview.shape[1], 56), (30, 30, 30), -1)
            cv2.putText(
                preview,
                "1:student_id  2:lecturer_id  3:badge_id  0:negative  Q:quit",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
            cv2.putText(
                preview,
                summary,
                (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 180),
                1,
            )
            cv2.imshow("SmartLiftGuard Capture", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in KEYS:
                label = KEYS[key]
                filename = f"{label}_{int(time.time() * 1000)}.jpg"
                cv2.imwrite(os.path.join(OUT_ROOT, label, filename), frame)
                counts[label] += 1
                print(f"Saved {label}/{filename} (total {counts[label]})")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
