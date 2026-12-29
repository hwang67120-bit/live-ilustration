import numpy as np
import cv2

from .types import Box, FrameShape
from .body_region import _has_valid_mask_overlap

def count_part_pixels(
    part_masks: np.ndarray,
    part_names: list[str],
) -> dict[str, int]:

    if part_masks.ndim != 3:
        raise ValueError("잘못된 마스크 형태입니다")

    if part_masks.dtype != np.bool_:
        raise ValueError("잘못된 마스크 자료형입니다")

    if part_masks.shape[0] != 19:
        raise ValueError("잘못된 마스크 개수입니다")

    if len(part_names) != 19:
        raise ValueError("잘못된 파츠 이름 개수입니다")

    part_pixel_counts = {}

    for part_index, part_name in enumerate(part_names):

        part_mask = part_masks[part_index]

        pixel_count = int(
            np.count_nonzero(part_mask)
        )

        part_pixel_counts[part_name] = pixel_count

    return part_pixel_counts


def find_missing_parts(
    part_pixel_count: dict[str, int],
    required_parts: list[str],
) -> list[str]:

    missing_parts = []

    for part_name in required_parts:

        pixel_count = part_pixel_count.get(part_name, 0)

        if pixel_count <= 0:

            missing_parts.append(part_name)

    return missing_parts


def find_small_parts(
    part_pixel_counts: dict[str, int],
    frame_shape: FrameShape,
    min_area_ratios: dict[str, float],
) -> list[str]:

    if len(frame_shape) != 2 or min(frame_shape) <= 0:
        raise ValueError("잘못된 프레임 크기입니다")

    height,width = frame_shape

    frame_area = height * width

    small_parts = []

    for part_name, min_area_ratio in min_area_ratios.items():

        if not 0.0 <= min_area_ratio <= 1.0 :
            raise ValueError("잘못된 최소 면적 비율입니다.")

        pixel_count = part_pixel_counts.get(part_name, 0)

        if pixel_count <= 0:

            continue

        area_ratio = pixel_count / frame_area


        if area_ratio < min_area_ratio:

            small_parts.append(part_name)

    return small_parts

def get_part_box(
    part_mask: np.ndarray,
) -> Box | None:

    if part_mask.ndim != 2:
        raise ValueError("잘못된 파츠 마스크 형태입니다")

    if part_mask.dtype != np.bool:
        raise ValueError("잘못된 마스크 자료형입니다")

    y_coords, x_coords = np.nonzero(part_mask)

    if x_coords.size == 0:

        return None

    x1 = int(x_coords.min())
    y1 = int(y_coords.min())
    x2 = int(x_coords.max()) + 1
    y2 = int(y_coords.max()) + 1

    return (x1, y1, x2, y2)

def is_valid_part_position(
    part_mask: np.ndarray,
    reference_box: Box | None,
    min_overlap_ratio: float = 0.8,
) -> bool:

    if not 0.0 <= min_overlap_ratio <= 1.0:
        raise ValueError("잘못된 최소 포함 비율입니다")

    if part_mask.ndim != 2:
        raise ValueError("잘못된 파츠 마스크 형태입니다")

    if part_mask.dtype != np.bool_:
        raise ValueError("잘못된 마스크 자료형입니다")

    if reference_box is None:
        return False

    height, width = part_mask.shape

    x1, y1, x2, y2 = reference_box

    if x1 < 0 or y1 < 0:
        return False

    if x2 > width or y2 > height:
        return False

    if x2 <= x1 or y2 <= y1:
        return False

    return bool(
        _has_valid_mask_overlap(
            binary_mask=part_mask,
            box=reference_box,
            min_overlap_ratio=min_overlap_ratio,
        )
    )

def get_part_component_areas(
    part_mask: np.ndarray,
) -> list[int]:

    if part_mask.ndim != 2:
        raise ValueError("잘못된 마스크 형태입니다")

    if part_mask.dtype != np.bool:
        raise ValueError("잘못된 마스크 형태입니다")

    if min(part_mask.shape) <= 0:
        raise ValueError("잘못된 프레임 크기입니다")

    binary_mask = part_mask.astype(
        np.uint8
    )

    component_count, _, statistics, _ = cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )

    component_areas = []

    for component_index in range(1, component_count):

        pixel_count = int(
            statistics[
                component_index,
                cv2.CC_STAT_AREA
            ]
        )

        component_areas.append(pixel_count)

    return component_areas

def is_valid_part_connectivity(
    part_mask: np.ndarray,
    min_overlap_ratio: int,
    max_overlap_ratio: int,
    min_pixel_count: int
) -> bool:

    if min_overlap_ratio < 1:
        raise ValueError("잘못된 최소 연결 영역 개수입니다")

    if max_overlap_ratio < min_overlap_ratio:
        raise ValueError("잘못된 최대 연결 영역 개수 입니다")

    if min_pixel_count < 1:
        raise ValueError("잘못된 최소 픽셀 개수 입니다")


    component_areas = get_part_component_areas(part_mask)

    valid_component_areas = 0

    for pixel_count in component_areas:

        if pixel_count < min_pixel_count:
            continue

        valid_component_areas += 1

    return min_overlap_ratio <= valid_component_areas <= max_overlap_ratio

