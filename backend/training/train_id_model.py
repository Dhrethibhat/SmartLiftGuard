"""Train a single lightweight YOLOv8n ID model (student_id, lecturer_id, badge_id).

Usage:
  python train_id_model.py
  python train_id_model.py --data path/to/data.yaml --epochs 60 --imgsz 416
"""

import argparse
import os
import shutil

from ultralytics import YOLO


HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "data.yaml")
TARGET_MODEL = os.path.join(os.path.dirname(HERE), "models", "id_combined.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train combined SmartLiftGuard ID detector.")
    parser.add_argument("--data", default=DEFAULT_DATA, help="Path to YOLO data.yaml")
    parser.add_argument("--epochs", type=int, default=60, help="Training epochs (default: 60)")
    parser.add_argument("--imgsz", type=int, default=416, help="Image size (default: 416)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    args = parser.parse_args()

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=os.path.join(HERE, "runs"),
        name="id_combined",
        exist_ok=True,
    )

    best_pt = os.path.join(str(results.save_dir), "weights", "best.pt")
    if not os.path.isfile(best_pt):
        raise FileNotFoundError(f"Expected trained weights not found: {best_pt}")

    os.makedirs(os.path.dirname(TARGET_MODEL), exist_ok=True)
    shutil.copy2(best_pt, TARGET_MODEL)
    print(f"Copied trained model to {TARGET_MODEL}")
    print("Run backend with:  $env:SLG_COMBINED_ID_MODEL='id_combined.pt'; uvicorn main:app --reload")


if __name__ == "__main__":
    main()
