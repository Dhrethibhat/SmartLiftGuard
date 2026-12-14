import cv2
from detection import detect_frame


def run_video(source=0):

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Unable to open camera or video.")
        return

    print("Smart Lift Guard started. Press Q to stop.")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("Video processing completed.")
            break

        # Run YOLO detection
        detections = detect_frame(frame)

        # Display detected objects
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
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("Smart Lift Guard", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_camera():
    run_video(0)


def run_recorded_video(video_path):
    run_video(video_path)