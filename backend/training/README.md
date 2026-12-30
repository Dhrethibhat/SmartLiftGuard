# Retraining the Combined ID Model (`id_combined.pt`)

Why: the existing `student_id.pt` (`yolo26s.pt`, 300 epochs) collapsed to predicting a full-frame `unlabeled` class and outputs zero `Red_idcard` detections, while also slowing live inference to `0.2 FPS`.

Replacing `lecturer_id.pt`, `badge.pt`, and `student_id.pt` with **one** clean `yolov8n.pt` model fixes both accuracy and FPS.

## 4 Quick Steps
1. **Capture photos (50–100 per class + ~30 empty/no-ID negatives):**
   ```powershell
   cd d:\SmartLiftGuard\SmartLiftGuard\backend\training
   python capture_ids.py
   ```
   - `1` = `student_id` (vary distance, tilt, holding card, lanyard only, different shirts/lighting)
   - `2` = `lecturer_id` (blue ID card + lanyard)
   - `3` = `badge_id` (authorized badge)
   - `0` = `negative` (no ID / empty background — leave unannotated in step 2!)
   - `Q` = quit

2. **Label bounding boxes tightly around the ID card + lanyard** (e.g. Roboflow, Label Studio, or CVAT) using **only** these 3 classes:
   - `0: student_id`
   - `1: lecturer_id`
   - `2: badge_id`
   - **Never add an `unlabeled` class.** Export in **YOLOv8 format** into `backend/training/dataset/` (matching `data.yaml`).

3. **Train** (local or upload the zipped dataset to Google Colab GPU for ~3–5 min training):
   ```powershell
   python train_id_model.py --epochs 60 --imgsz 416
   ```
   This automatically copies `best.pt` to `backend/models/id_combined.pt`.

4. **Activate the new model** (no code edits needed):
   ```powershell
   cd d:\SmartLiftGuard\SmartLiftGuard\backend
   $env:SLG_COMBINED_ID_MODEL="id_combined.pt"
   uvicorn main:app --reload
   ```
