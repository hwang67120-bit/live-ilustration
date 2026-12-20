import math

import numpy as np

from .body_region import _is_valid_frame_mask
from .types import (
    Box,
    FloatBox,
    FrameShape,
    PersonLocationRequest,
    PersonLocationResult,
    PersonDetection,
)


def clamp_box_to_bounds(box: FloatBox, frame_shape: FrameShape) -> FloatBox | None:
    """좌표의 소수 부분을 유지하면서 프레임 밖의 영역을 자른다."""
    height, width = frame_shape
    if height <= 0 or width <= 0 or not all(map(math.isfinite, box)):
        return None

    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def box_area(box: Box) -> int:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def clamp_and_validate_person_box(
    raw_box: FloatBox,
    request: PersonLocationRequest,
    score: float = 1.0,
    person_mask: np.ndarray | None = None,
) -> PersonLocationResult | None:
    if not math.isfinite(score) or score < request.min_score:
        return None
    bounds = clamp_box_to_bounds(raw_box, request.frame_shape)
    if bounds is None:
        return None

    x1, y1, x2, y2 = map(math.floor, bounds)
    box = (x1, y1, x2, y2)
    if min(x2 - x1, y2 - y1) < max(1, request.min_box_size):
        return None

    height, width = request.frame_shape
    if box_area(box) / (height * width) < request.min_area_ratio:
        return None
    if person_mask is not None and not _is_valid_frame_mask(person_mask, request.frame_shape):
        return None

    return PersonLocationResult(
        box=box,
        frame_shape=request.frame_shape,
        score=score,
        person_mask=person_mask,
        clipped=bounds != raw_box,
    )


def clamp_box_to_part_frame(box: FloatBox, frame_shape: FrameShape) -> dict[str, object] | None:
    bounds = clamp_box_to_bounds(box, frame_shape)
    if bounds is None:
        return None

    x1, y1, x2, y2 = bounds
    return {
        "box": bounds,
        "size": (x2 - x1, y2 - y1),
        "center": ((x1 + x2) / 2, (y1 + y2) / 2),
        "clipped": bounds != box,
    }

def validate_person_detections(
    detections: list[PersonDetection],
    request: PersonLocationRequest,
) -> list[PersonLocationResult]:

    valid_persons = []

    for detection in detections:

        result = clamp_and_validate_person_box(
            raw_box=detection.raw_box,
            request=request,
            score=detection.reliability,
            person_mask=detection.person_mask,
        )

        if result is None:
            continue

        valid_persons.append(result)

    return valid_persons


