"""Geometry overlap helpers for wheelchair exemption."""

from typing import Sequence


Box = Sequence[float]


def expand_box_upward(box: Box, expand_up: float) -> list[float]:
    """Expand a bounding box upward by `expand_up * height` to cover seated riders."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    height = max(0.0, y2 - y1)
    return [x1, max(0.0, y1 - expand_up * height), x2, y2]


def student_wheelchair_overlap(
    student_box: Box,
    wheelchair_box: Box,
    expand_up: float = 0.6,
) -> float:
    """Return intersection_area / student_box_area against an upward-expanded wheelchair box."""
    sx1, sy1, sx2, sy2 = map(float, student_box)
    wx1, wy1, wx2, wy2 = expand_box_upward(wheelchair_box, expand_up)

    inter_w = max(0.0, min(sx2, wx2) - max(sx1, wx1))
    inter_h = max(0.0, min(sy2, wy2) - max(sy1, wy1))
    inter_area = inter_w * inter_h

    student_area = max(1.0, (sx2 - sx1) * (sy2 - sy1))
    return inter_area / student_area


def is_student_exempt(
    student_box: Box,
    wheelchair_boxes: Sequence[Box],
    overlap_threshold: float = 0.3,
    expand_up: float = 0.6,
) -> bool:
    """Return True if a student box overlaps any expanded wheelchair box >= threshold."""
    for wc_box in wheelchair_boxes:
        if student_wheelchair_overlap(student_box, wc_box, expand_up=expand_up) >= overlap_threshold:
            return True
    return False
