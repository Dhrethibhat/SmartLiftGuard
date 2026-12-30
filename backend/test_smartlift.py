"""Unit tests for ID-based SmartLiftGuard (lecturer ID, badge ID, student ID, wheelchair, no ID)."""

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from access_service import StateSmoother
from database import create_table, get_all_detections, get_summary_from_db, save_event
import detection as det_mod
from matching import is_student_exempt, student_wheelchair_overlap


def _lecturer(box=(50, 120, 110, 200), conf=0.88):
    return {"model": "lecturer_id", "class_name": "lecturer", "confidence": conf, "box": list(box)}


def _badge(box=(60, 120, 120, 190), conf=0.82):
    return {"model": "badge", "class_name": "batch", "confidence": conf, "box": list(box)}


def _student(box=(200, 120, 260, 210), conf=0.85, exempt=False, accompanied=False):
    return {
        "model": "student_id",
        "class_name": "Red_idcard",
        "confidence": conf,
        "box": list(box),
        "exempt": exempt,
        "accompanied": accompanied,
    }


def _wheelchair(box=(160, 220, 300, 380), conf=0.88):
    return {"model": "wheelchair", "class_name": "wheelchair", "confidence": conf, "box": list(box)}


class FakeClock:
    """Deterministic monotonic clock for testing smoothing, hold time, and cooldown."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class TestIdBasedAccessControl(unittest.TestCase):
    """Verify lecturer, badge, student, accompanied, wheelchair, no-ID, and smoothing rules."""

    def test_case1_lecturer_requires_confirmation_and_allows_no_siren(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        res = {"lecturers": [_lecturer()], "badges": [], "students": [], "wheelchairs": []}

        # Single-frame lecturer hit does NOT log immediately (blocks 1-frame false positives)
        out1 = smoother.update(res, source="live")
        self.assertEqual(out1["state"], "ALLOWED")
        self.assertEqual(len(logged), 0)

        # Second confirmed frame logs lecturer_id and displays banner
        clock.advance(0.2)
        out2 = smoother.update(res, source="live")
        self.assertEqual(out2["state"], "ALLOWED")
        self.assertEqual(out2["siren_status"], "NO SIREN")
        self.assertEqual(out2["banner"], "ACCESS ALLOWED - LECTURER ID")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["detected_class"], "lecturer_id")

    def test_badge_requires_confirmation_and_allows_no_siren(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        res = {"lecturers": [], "badges": [_badge()], "students": [], "wheelchairs": []}

        smoother.update(res, source="live")
        self.assertEqual(len(logged), 0)

        clock.advance(0.2)
        out = smoother.update(res, source="live")
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["siren_status"], "NO SIREN")
        self.assertEqual(out["banner"], "ACCESS ALLOWED - BADGE ID")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["detected_class"], "badge_id")

    def test_case2_student_alone_denied_with_siren(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        res = {"lecturers": [], "badges": [], "students": [_student()], "wheelchairs": []}

        out1 = smoother.update(res, source="live")
        self.assertEqual(out1["state"], "ALLOWED")  # 1 of 4 < K=2
        self.assertEqual(len(logged), 0)

        clock.advance(0.2)
        out2 = smoother.update(res, source="live")
        self.assertEqual(out2["state"], "NOT ALLOWED")
        self.assertEqual(out2["siren_status"], "SIREN")
        self.assertEqual(out2["banner"], "ACCESS DENIED - STUDENT ID DETECTED")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["detected_class"], "student_id")
        self.assertEqual(logged[0]["access_decision"], "NOT ALLOWED")

    def test_case3_student_with_lecturer_allowed_after_confirmation(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        solo = {"lecturers": [], "badges": [], "students": [_student()], "wheelchairs": []}
        with_lec = {"lecturers": [_lecturer()], "badges": [], "students": [_student(accompanied=True)], "wheelchairs": []}

        # First put system into NOT ALLOWED
        smoother.update(solo)
        clock.advance(0.2)
        self.assertEqual(smoother.update(solo)["state"], "NOT ALLOWED")

        # Single-frame lecturer flicker holds state; 2nd confirmed frame switches to ALLOWED immediately
        clock.advance(0.2)
        smoother.update(with_lec)
        clock.advance(0.2)
        out = smoother.update(with_lec)
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["siren_status"], "NO SIREN")
        self.assertEqual(out["banner"], "ACCESS ALLOWED - STUDENT WITH LECTURER")
        classes = [e["detected_class"] for e in logged]
        self.assertIn("lecturer_id", classes)
        self.assertIn("student_accompanied", classes)

    def test_student_with_badge_allowed_after_confirmation(self) -> None:
        clock = FakeClock()
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=None)
        res = {"lecturers": [], "badges": [_badge()], "students": [_student(accompanied=True)], "wheelchairs": []}
        smoother.update(res)
        clock.advance(0.2)
        out = smoother.update(res)
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["banner"], "ACCESS ALLOWED - STUDENT WITH BADGE")

    def test_student_on_wheelchair_exempt_requires_confirmation(self) -> None:
        wc_box = [100, 220, 240, 380]
        st_box = [110, 120, 230, 320]
        self.assertGreaterEqual(student_wheelchair_overlap(st_box, wc_box, expand_up=0.6), 0.3)
        self.assertTrue(is_student_exempt(st_box, [wc_box]))

        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        res = {"lecturers": [], "badges": [], "students": [_student(box=st_box, exempt=True)], "wheelchairs": [_wheelchair(box=wc_box)]}

        # 1st frame: not logged yet (blocks 1-frame chair false positives)
        smoother.update(res)
        self.assertEqual(len(logged), 0)

        # 2nd confirmed frame: ALLOWED - WHEELCHAIR USER, logged with exempt=1
        clock.advance(0.2)
        out = smoother.update(res)
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["siren_status"], "NO SIREN")
        self.assertEqual(out["banner"], "ACCESS ALLOWED - WHEELCHAIR USER")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["exempt"], 1)

    def test_wheelchair_plus_separate_student_denied(self) -> None:
        wc_box = [80, 220, 200, 380]
        exempt_st = [90, 120, 190, 320]
        other_st = [400, 120, 480, 220]
        self.assertTrue(is_student_exempt(exempt_st, [wc_box]))
        self.assertFalse(is_student_exempt(other_st, [wc_box]))

        clock = FakeClock()
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=None)
        res = {
            "lecturers": [],
            "badges": [],
            "students": [_student(box=exempt_st, exempt=True), _student(box=other_st, exempt=False)],
            "wheelchairs": [_wheelchair(box=wc_box)],
        }
        smoother.update(res)
        clock.advance(0.2)
        out = smoother.update(res)
        self.assertEqual(out["state"], "NOT ALLOWED")
        self.assertEqual(out["siren_status"], "SIREN")

    def test_one_frame_wheelchair_flicker_no_false_siren(self) -> None:
        clock = FakeClock()
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=None)
        exempt_res = {"lecturers": [], "badges": [], "students": [_student(exempt=True)], "wheelchairs": [_wheelchair()]}
        flicker_res = {"lecturers": [], "badges": [], "students": [_student(exempt=False)], "wheelchairs": []}

        smoother.update(exempt_res)
        clock.advance(0.2)
        self.assertEqual(smoother.update(flicker_res)["state"], "ALLOWED")
        clock.advance(0.2)
        self.assertEqual(smoother.update(exempt_res)["state"], "ALLOWED")

    def test_hold_time_and_cooldown(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        solo = {"lecturers": [], "badges": [], "students": [_student()], "wheelchairs": []}
        empty = {"lecturers": [], "badges": [], "students": [], "wheelchairs": []}

        smoother.update(solo)
        clock.advance(0.2)
        self.assertEqual(smoother.update(solo)["state"], "NOT ALLOWED")
        self.assertEqual(len(logged), 1)

        clock.advance(1.0)
        self.assertEqual(smoother.update(empty)["state"], "NOT ALLOWED")  # inside 2s hold
        clock.advance(1.1)
        self.assertEqual(smoother.update(empty)["state"], "ALLOWED")  # past 2s hold

        # Re-confirm within 5s cooldown -> still 1 logged denied event
        clock.advance(0.2)
        smoother.update(solo)
        clock.advance(0.2)
        smoother.update(solo)
        self.assertEqual(len(logged), 1)

        # Past 5s cooldown -> logs second denied event
        clock.advance(3.0)
        smoother.update(solo)
        self.assertEqual(len(logged), 2)

    def test_detection_skips_badge_when_lecturer_and_skips_wheelchair_appropriately(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        called = []

        def fake_predict_lec(model_key, frame, conf, accepted_classes, imgsz, max_area_ratio=None):
            called.append(model_key)
            if model_key == "person":
                return [{"model": "person", "class_name": "person", "confidence": 0.90, "box": [100, 80, 260, 400]}]
            if model_key == "lecturer_id":
                return [_lecturer()]
            if model_key == "student_id":
                return [_student()]
            return []

        with patch.object(det_mod, "MODEL_CONFIG", det_mod.MODEL_CONFIG.__class__(run_legacy_student_model=True)):
            with patch.dict(det_mod.models, {"person": MagicMock()}, clear=True):
                with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict_lec):
                    with patch.object(det_mod, "_classify_id_box_color", return_value="blue"):
                        out = det_mod.detect_frame(frame, frame_index=0)

        self.assertNotIn("badge", called)
        self.assertNotIn("wheelchair", called)
        self.assertEqual(out["accompanied_count"], 1)
        self.assertEqual(out["non_exempt_count"], 0)

    def test_combined_id_model_fast_path(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        called = []

        def fake_predict(model_key, frame, conf, accepted_classes, imgsz, max_area_ratio=None):
            called.append(model_key)
            if model_key == "person":
                return [{"model": "person", "class_name": "person", "confidence": 0.92, "box": [100, 80, 320, 420]}]
            if model_key == "id_combined":
                return [
                    {"model": "id_combined", "class_name": "student_id", "confidence": 0.88, "box": [180, 140, 260, 260]},
                ]
            return []

        with patch.dict(det_mod.models, {"person": MagicMock(), "id_combined": MagicMock()}, clear=True):
            with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict):
                out = det_mod.detect_frame(frame, frame_index=0)

        self.assertEqual(called, ["person", "id_combined", "wheelchair"])
        self.assertEqual(out["student_count"], 1)
        self.assertEqual(out["non_exempt_count"], 1)
        self.assertTrue(out["has_non_exempt_student"])

    def test_oversized_false_positive_box_filtered(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_box = MagicMock()
        fake_box.cls = [0]
        fake_box.conf = [0.62]
        fake_box.xyxy = [np.array([0, 0, 560, 410], dtype=float)]
        fake_result = MagicMock()
        fake_result.boxes = [fake_box]
        fake_model = MagicMock()
        fake_model.names = {0: "batch"}
        fake_model.predict.return_value = [fake_result]

        with patch.dict(det_mod.models, {"badge": fake_model}, clear=True):
            dets = det_mod._predict_boxes("badge", frame, 0.55, ("batch",), 416, max_area_ratio=0.45)
        self.assertEqual(dets, [])

    def test_database_summary_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            create_table(db_path=db_path)
            save_event("lecturer_id", 0.90, "live", exempt=0, db_path=db_path)
            save_event("badge_id", 0.85, "live", exempt=0, db_path=db_path)
            save_event("student_accompanied", 0.80, "live", exempt=0, db_path=db_path)
            save_event("student_id", 0.78, "live", exempt=1, db_path=db_path)
            save_event("student_id", 0.88, "live", exempt=0, db_path=db_path)

            rows = get_all_detections(db_path=db_path)
            summary = get_summary_from_db(db_path=db_path)
            self.assertEqual(len(rows), 5)
            self.assertEqual(summary["total_detections"], 5)
            self.assertEqual(summary["lecturer_count"], 1)
            self.assertEqual(summary["badge_count"], 1)
            self.assertEqual(summary["student_count"], 3)
            self.assertEqual(summary["accompanied_count"], 1)
            self.assertEqual(summary["wheelchair_exemptions"], 1)
            self.assertEqual(summary["allowed"], 4)
            self.assertEqual(summary["alerts_triggered"], 1)

    def test_case4_person_no_id_denied_with_siren(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        person_no_id = {"model": "person", "class_name": "person", "confidence": 0.90, "box": [120, 80, 280, 400], "exempt": False}
        res = {"lecturers": [], "badges": [], "students": [], "no_id_persons": [person_no_id], "wheelchairs": []}

        smoother.update(res, source="live")
        clock.advance(0.2)
        out = smoother.update(res, source="live")
        self.assertEqual(out["state"], "NOT ALLOWED")
        self.assertEqual(out["siren_status"], "SIREN")
        self.assertEqual(out["banner"], "ACCESS DENIED - NO ID DETECTED")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["detected_class"], "no_id")
        self.assertEqual(logged[0]["access_decision"], "NOT ALLOWED")

    def test_person_no_id_on_wheelchair_allowed_exempt_after_confirmation(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=lambda **kw: logged.append(kw))
        person_wc = {"model": "person", "class_name": "person", "confidence": 0.88, "box": [110, 120, 230, 320], "exempt": True}
        res = {"lecturers": [], "badges": [], "students": [], "no_id_persons": [person_wc], "wheelchairs": [_wheelchair()]}

        smoother.update(res, source="live")
        self.assertEqual(len(logged), 0)

        clock.advance(0.2)
        out = smoother.update(res, source="live")
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["siren_status"], "NO SIREN")
        self.assertEqual(out["banner"], "ACCESS ALLOWED - WHEELCHAIR USER")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["detected_class"], "no_id")
        self.assertEqual(logged[0]["exempt"], 1)

    def test_detection_runs_person_only_when_no_id_detected(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        called = []

        def fake_predict_no_person(model_key, frame, conf, accepted_classes, imgsz, max_area_ratio=None):
            called.append(model_key)
            return []

        with patch.dict(det_mod.models, {"person": MagicMock()}, clear=True):
            with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict_no_person):
                out_empty = det_mod.detect_frame(frame, frame_index=0)

        self.assertEqual(called, ["person"])
        self.assertEqual(out_empty["no_id_count"], 0)
        self.assertFalse(out_empty["has_non_exempt_student"])

        called.clear()

        def fake_predict_person_only(model_key, frame, conf, accepted_classes, imgsz, max_area_ratio=None):
            called.append(model_key)
            if model_key == "person":
                return [{"model": "person", "class_name": "person", "confidence": 0.89, "box": [100, 80, 250, 380]}]
            return []

        with patch.dict(det_mod.models, {"person": MagicMock()}, clear=True):
            with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict_person_only):
                out = det_mod.detect_frame(frame, frame_index=0)

        self.assertIn("person", called)
        self.assertIn("wheelchair", called)
        self.assertEqual(out["no_id_count"], 1)
        self.assertTrue(out["has_non_exempt_student"])

        called.clear()

        def fake_predict_lec(model_key, frame, conf, accepted_classes, imgsz, max_area_ratio=None):
            called.append(model_key)
            if model_key == "person":
                return [{"model": "person", "class_name": "person", "confidence": 0.89, "box": [100, 80, 250, 380]}]
            if model_key == "lecturer_id":
                return [_lecturer()]
            return []

        with patch.dict(det_mod.models, {"person": MagicMock()}, clear=True):
            with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict_lec):
                with patch.object(det_mod, "_classify_id_box_color", return_value="blue"):
                    out2 = det_mod.detect_frame(frame, frame_index=0)

        self.assertNotIn("wheelchair", called)
        self.assertEqual(out2["no_id_count"], 0)

    def test_red_lanyard_misdetected_as_lecturer_is_reclassified_as_student(self) -> None:
        frame = np.full((480, 640, 3), 200, dtype=np.uint8)
        frame[100:260, 240:265] = (30, 30, 200)

        def fake_predict(model_key, frame, conf, accepted_classes, imgsz, max_area_ratio=None):
            if model_key == "person":
                return [{"model": "person", "class_name": "person", "confidence": 0.92, "box": [120, 60, 400, 440]}]
            if model_key == "lecturer_id":
                return [_lecturer(box=(200, 120, 310, 320), conf=0.60)]
            return []

        with patch.dict(det_mod.models, {"person": MagicMock()}, clear=True):
            with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict):
                out = det_mod.detect_frame(frame, frame_index=0)

        self.assertEqual(out["lecturer_count"], 0)
        self.assertEqual(out["student_count"], 1)
        self.assertEqual(out["non_exempt_count"], 1)
        self.assertTrue(out["has_non_exempt_student"])

    def test_chest_lanyard_detector_red_blue_and_rejects_solid_blue_shirt(self) -> None:
        # 1. White shirt with narrow vertical red lanyard straps -> student_id
        img_red = np.full((400, 300, 3), 235, dtype=np.uint8)
        img_red[150:320, 120:132] = (30, 30, 210)
        img_red[150:320, 168:180] = (30, 30, 210)
        hit_red = det_mod._detect_chest_lanyard(img_red, [40, 20, 260, 380])
        self.assertIsNotNone(hit_red)
        self.assertEqual(hit_red["model"], "student_id")

        # 2. White shirt with narrow vertical bright-blue lanyard straps -> lecturer_id
        img_blue = np.full((400, 300, 3), 235, dtype=np.uint8)
        img_blue[150:320, 120:132] = (230, 110, 20)
        img_blue[150:320, 168:180] = (230, 110, 20)
        hit_blue = det_mod._detect_chest_lanyard(img_blue, [40, 20, 260, 380])
        self.assertIsNotNone(hit_blue)
        self.assertEqual(hit_blue["model"], "lecturer_id")

        # 3. Solid bright-blue shirt with NO straps -> MUST return None (never grant access!)
        img_shirt = np.full((400, 300, 3), (230, 110, 20), dtype=np.uint8)
        hit_shirt = det_mod._detect_chest_lanyard(img_shirt, [40, 20, 260, 380])
        self.assertIsNone(hit_shirt)


if __name__ == "__main__":
    unittest.main()
