import numpy as np

from .types import Box, FrameShape


def place_person_mask(
    local_mask: np.ndarray,
    box: Box,
    frame_shape: FrameShape,
    min_pixels: int = 1,
) -> dict[str, object] | None:
    height, width = frame_shape
    x1, y1, x2, y2 = box

    if height <= 0 or width <= 0 or min_pixels <= 0:
        return None
    if not isinstance(local_mask, np.ndarray) or local_mask.ndim != 2:
        return None

    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > width or y2 > height:
        return None

    expected_h = y2 - y1
    expected_w = x2 - x1

    if local_mask.shape != (expected_h, expected_w):
        return None

    full_mask = np.zeros((height, width), dtype=bool)
    full_mask[y1:y2, x1:x2] = local_mask

    pixel_count = int(np.count_nonzero(full_mask))
    if pixel_count < min_pixels:
        return None

    return {
        "mask": full_mask,
        "shape": full_mask.shape,
        "pixel_count": pixel_count,
    }


def place_person_part_mask(
    local_mask: np.ndarray,
    part_box: Box,
    frame_shape: FrameShape,
    min_pixels: int = 1,
) -> dict[str, object] | None:
    return place_person_mask(local_mask, part_box, frame_shape, min_pixels)
