# SmartLift_Guard

## How it works (ID-based access control with wheelchair exemption)

SmartLiftGuard is a monitoring and alert aid (it does not physically control the lift) that uses four active YOLOv8 models — `lecturer_id.pt`, `badge.pt`, `student_id.pt`, and `wheelchair.pt` — with **no uniform model**.

### Access Control Rules
1. **Lecturer ID (blue ID) present** → **ALLOWED** (`NO SIREN`).
2. **Badge ID present** → **ALLOWED** (`NO SIREN`).
3. **Student ID (red/maroon ID) with a Lecturer or Badge** → **ALLOWED** (`NO SIREN`, logged as `student_accompanied`).
4. **Student ID alone**:
   - Overlapping an upward-expanded wheelchair box (`WHEELCHAIR_OVERLAP=0.3`, `WHEELCHAIR_EXPAND_UP=0.6`) → **ALLOWED** (`NO SIREN`, logged with `exempt=1`).
   - Not overlapping a wheelchair → **NOT ALLOWED** (`SIREN`, logged as denied alert after `K=2` of `M=4` confirmation).
5. **Person detected with NO ID** (checked via `yolov8n.pt` only when no lecturer/badge/student ID was found):
   - Overlapping an upward-expanded wheelchair box → **ALLOWED** (`NO SIREN`, logged as `no_id` with `exempt=1`).
   - Not overlapping a wheelchair → **NOT ALLOWED** (`SIREN`, banner `ACCESS DENIED - NO ID DETECTED`, logged as `no_id`).
6. **Empty frame (no person, no ID)** → **ALLOWED** (`NO SIREN`, no alert rows).

### Efficiency & Filtering
- **Priority early exit**: `badge.pt` is skipped when a lecturer is already detected; `wheelchair.pt` runs **only** when a student ID is detected with no lecturer/badge present.
- **Throttled student ID checks**: `student_id.pt` runs every `SLG_STUDENT_ID_SKIP` inferred frames (default `2`) while `StateSmoother` avoids diluting the `K/M` window on skipped frames.
- **Noise filtering**: Excludes `unlabeled` (from `student_id.pt`), non-wheelchair classes (from `wheelchair.pt`), and degenerate oversized ID/badge boxes covering more than `SLG_MAX_ID_AREA_RATIO` (`45%`) of the frame.
- **Configuration**: All tunables live in `backend/config.py` (overridable via `SLG_*` environment variables), including optional OpenVINO/ONNX CPU weights with automatic `.pt` fallback.
