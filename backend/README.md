# SmartLift_Guard

## How it works (student-only mode with wheelchair exemption)

SmartLiftGuard is a monitoring and alert aid (it does not physically control the lift) designed to detect students approaching a lift while exempting wheelchair users.

### Detection & Decision Flow
1. **Uniform Check (`uniform.pt`)**: Runs on the full frame first. If a student uniform is detected above threshold, `student_id.pt` is skipped (early exit).
2. **Student ID Fallback (`student_id.pt`)**: Runs only when no uniform is detected and only every `N` inferred frames (`SLG_STUDENT_ID_SKIP`, default `3`).
3. **Conditional Wheelchair Check (`wheelchair.pt`)**: Runs **only** when at least one student detection is present. Each wheelchair box is expanded upward by `WHEELCHAIR_EXPAND_UP` (`0.6 × height`) so a seated rider above the chair is covered.
4. **Per-Student Exemption**: A student is `EXEMPT` if `intersection_area / student_box_area >= WHEELCHAIR_OVERLAP` (`0.3`). If another non-exempt student is also in the frame, the lift status is `NOT ALLOWED`.
5. **Temporal Smoothing & Logging**: `StateSmoother` requires a non-exempt student in at least `K` of the last `M` inference cycles (`K=2, M=4`) before switching to `NOT ALLOWED`, holds for `2.0 s` after the student leaves, and logs one database row per event with a `5.0 s` cooldown.

### Configuration
All tunables live in `backend/config.py` (with optional `SLG_*` environment variable overrides), including `combined_student_model` to swap `uniform.pt + student_id.pt` for a single 2-class model via config only, and `use_optimized_cpu_weights` for OpenVINO/ONNX CPU weights with automatic `.pt` fallback.
