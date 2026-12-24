"""Unit tests for student-only lift monitoring and wheelchair exemption."""

import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from access_service import StateSmoother
from database import create_table, get_all_detections, get_summary_from_db, save_event
import detection as det_mod
from matching import is_student_exempt, student_wheelchair_overlap


def _student(box=(100, 100, 220, 340), cls="third_year", conf=0.85, exempt=False):
    return {
        "model": "uniform",
        "class_name": cls,
        "confidence": conf,
        "box": list(box),
        "exempt": exempt,
    }


def _wheelchair(box=(90, 220, 230, 380), conf=0.88):
    return {
        "model": "wheelchair",
        "class_name": "wheelchair",
        "confidence": conf,
        "box": list(box),
    }


class FakeClock:
    """Deterministic monotonic clock for testing smoothing, hold time, and cooldown."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class TestWheelchairExemptionAndSmoothing(unittest.TestCase):
    """Tests for overlap geometry, smoothing, hold time, and cooldown."""

    def test_student_alone_triggers_not_allowed_and_one_event(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(
            k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0,
            time_fn=clock,
            event_logger=lambda **kw: logged.append(kw),
        )
        res = {"students": [_student(exempt=False)], "wheelchairs": []}

        out1 = smoother.update(res, source="live")
        self.assertEqual(out1["state"], "ALLOWED")  # 1 of 4 < K=2
        self.assertEqual(len(logged), 0)

        clock.advance(0.2)
        out2 = smoother.update(res, source="live")
        self.assertEqual(out2["state"], "NOT ALLOWED")
        self.assertEqual(out2["siren_status"], "SIREN")
        self.assertEqual(out2["banner"], "STUDENT DETECTED - LIFT ACCESS NOT ALLOWED")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["exempt"], 0)

    def test_student_on_wheelchair_is_exempt_and_allowed(self) -> None:
        # Wheelchair box below student torso; upward expansion (0.6x) covers seated student
        wc_box = [100, 220, 240, 380]  # height 160 -> expanded y1 = 220 - 96 = 124
        st_box = [110, 120, 230, 320]
        overlap = student_wheelchair_overlap(st_box, wc_box, expand_up=0.6)
        self.assertGreaterEqual(overlap, 0.3)
        self.assertTrue(is_student_exempt(st_box, [wc_box], overlap_threshold=0.3, expand_up=0.6))

        clock = FakeClock()
        logged = []
        smoother = StateSmoother(
            k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0,
            time_fn=clock,
            event_logger=lambda **kw: logged.append(kw),
        )
        res = {"students": [_student(box=st_box, exempt=True)], "wheelchairs": [_wheelchair(box=wc_box)]}
        out = smoother.update(res, source="live")
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["siren_status"], "NO SIREN")
        self.assertEqual(out["banner"], "ALLOWED - WHEELCHAIR USER")
        self.assertEqual(len(logged), 1)
        self.assertEqual(logged[0]["exempt"], 1)

    def test_wheelchair_plus_separate_student_triggers_not_allowed(self) -> None:
        wc_box = [80, 220, 200, 380]
        exempt_student = [90, 120, 190, 320]
        other_student = [380, 100, 480, 340]

        self.assertTrue(is_student_exempt(exempt_student, [wc_box]))
        self.assertFalse(is_student_exempt(other_student, [wc_box]))

        clock = FakeClock()
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=None)
        res = {
            "students": [
                _student(box=exempt_student, exempt=True),
                _student(box=other_student, exempt=False),
            ],
            "wheelchairs": [_wheelchair(box=wc_box)],
        }
        smoother.update(res)
        clock.advance(0.2)
        out = smoother.update(res)
        self.assertEqual(out["state"], "NOT ALLOWED")
        self.assertEqual(out["siren_status"], "SIREN")

    def test_wheelchair_alone_is_allowed_with_no_logs(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(
            k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0,
            time_fn=clock,
            event_logger=lambda **kw: logged.append(kw),
        )
        res = {"students": [], "wheelchairs": [_wheelchair()]}
        for _ in range(5):
            out = smoother.update(res)
            clock.advance(0.3)
            self.assertEqual(out["state"], "ALLOWED")
            self.assertEqual(out["siren_status"], "NO SIREN")
            self.assertEqual(out["banner"], "ALLOWED - LIFT OPEN")
        self.assertEqual(len(logged), 0)

    def test_one_frame_wheelchair_flicker_does_not_trigger_siren(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(
            k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0,
            time_fn=clock,
            event_logger=lambda **kw: logged.append(kw),
        )
        exempt_res = {"students": [_student(exempt=True)], "wheelchairs": [_wheelchair()]}
        flicker_res = {"students": [_student(exempt=False)], "wheelchairs": []}

        smoother.update(exempt_res)
        clock.advance(0.2)
        # Single-frame miss of wheelchair
        out = smoother.update(flicker_res)
        self.assertEqual(out["state"], "ALLOWED")
        self.assertEqual(out["siren_status"], "NO SIREN")
        clock.advance(0.2)
        # Wheelchair returns on next frame
        out2 = smoother.update(exempt_res)
        self.assertEqual(out2["state"], "ALLOWED")
        self.assertEqual(out2["siren_status"], "NO SIREN")
        self.assertTrue(all(e["exempt"] == 1 for e in logged))

    def test_hold_time_keeps_not_allowed_until_elapsed(self) -> None:
        clock = FakeClock()
        smoother = StateSmoother(k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0, time_fn=clock, event_logger=None)
        student_res = {"students": [_student(exempt=False)], "wheelchairs": []}
        empty_res = {"students": [], "wheelchairs": []}

        smoother.update(student_res)
        clock.advance(0.2)
        self.assertEqual(smoother.update(student_res)["state"], "NOT ALLOWED")

        # Empty frame at +1.0s: still within 2.0s hold time
        clock.advance(1.0)
        self.assertEqual(smoother.update(empty_res)["state"], "NOT ALLOWED")

        # Empty frame at +2.1s: hold time elapsed -> ALLOWED
        clock.advance(1.1)
        self.assertEqual(smoother.update(empty_res)["state"], "ALLOWED")

    def test_cooldown_prevents_duplicate_event_rows(self) -> None:
        clock = FakeClock()
        logged = []
        smoother = StateSmoother(
            k=2, m=4, hold_seconds=2.0, cooldown_seconds=5.0,
            time_fn=clock,
            event_logger=lambda **kw: logged.append(kw),
        )
        res = {"students": [_student(exempt=False)], "wheelchairs": []}

        smoother.update(res)
        clock.advance(0.2)
        smoother.update(res)  # Logs event 1 at t=100.2
        self.assertEqual(len(logged), 1)

        clock.advance(2.0)  # t=102.2 (< 5s cooldown)
        smoother.update(res)
        self.assertEqual(len(logged), 1)

        clock.advance(3.5)  # t=105.7 (>= 5s cooldown)
        smoother.update(res)
        self.assertEqual(len(logged), 2)

    def test_wheelchair_model_skipped_when_no_student_detected(self) -> None:
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        called_models = []

        def fake_predict(model_key, frame, conf, accepted_classes):
            called_models.append(model_key)
            return []

        with patch.object(det_mod, "_predict_boxes", side_effect=fake_predict):
            out = det_mod.detect_frame(dummy_frame, frame_index=0)

        self.assertEqual(out["students"], [])
        self.assertNotIn("wheelchair", called_models)

    def test_database_summary_counts_match_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            create_table(db_path=db_path)
            save_event("third_year", 0.91, "live", exempt=0, db_path=db_path)
            save_event("student_id", 0.85, "video", exempt=0, db_path=db_path)
            save_event("uniform", 0.80, "live", exempt=1, db_path=db_path)

            rows = get_all_detections(db_path=db_path)
            summary = get_summary_from_db(db_path=db_path)
            self.assertEqual(len(rows), 3)
            self.assertEqual(summary["students_detected"], 3)
            self.assertEqual(summary["alerts_triggered"], 2)
            self.assertEqual(summary["wheelchair_exemptions"], 1)


if __name__ == "__main__":
    unittest.main()
