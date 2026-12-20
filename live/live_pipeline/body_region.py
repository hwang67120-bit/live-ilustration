from typing import TypeGuard

import numpy as np

from .types import FrameShape, Box, BodyRegionRequest


def _is_valid_frame_mask(
    mask: np.ndarray | None,
    frame_shape: FrameShape,
) -> TypeGuard[np.ndarray]:
    """전체 프레임과 마스크의 크기가 일치하는지 확인한다."""

    return (
        isinstance(mask, np.ndarray)
        and mask.ndim == 2
        and mask.shape == frame_shape
    )

def _has_valid_mask_overlap(
    binary_mask: np.ndarray,
    box: Box,
    min_overlap_ratio: float,
) -> bool:
    """전체 마스크 중 대표 인물 박스 내부에 포함된 비율을 검사한다."""

    x1, y1, x2, y2 = box

    box_mask= binary_mask[y1:y2, x1:x2]
    overlap_pixels= np.count_nonzero(box_mask)

    if overlap_pixels == 0:
        return False

    total_pixels= np.count_nonzero(binary_mask)
    overlap_ratio = overlap_pixels / total_pixels

    return overlap_ratio >= min_overlap_ratio



def build_body_region(
    primary_box: Box | None,
    frame_shape: FrameShape,
    mask: np.ndarray | None = None,
    min_overlap_ratio: float = 0.8,
) -> BodyRegionRequest:

    if not 0.0 <= min_overlap_ratio <= 1.0:
        raise ValueError("마스크 포함 비율은 0과 1 사이여야 합니다")

    # 1. 프레임 크기 및 대표 인물 존재 여부 검사
    if primary_box is None or len(frame_shape) != 2 or min(frame_shape) <= 0:
        return BodyRegionRequest(
            has_mask=False,
            mask=None,
            primary_box=None,
        )

    # 2. 좌표 분해
    height, width = frame_shape
    x1, y1, x2, y2 = primary_box

    # 3. 이미지 경계 보정
    cx1 = max(0, min(width, x1))
    cx2 = max(0, min(width, x2))
    cy1 = max(0, min(height, y1))
    cy2 = max(0, min(height, y2))

    # 4. 보정된 박스 유효성 검사
    if cx2 <= cx1 or cy2 <= cy1:
        return BodyRegionRequest(
            has_mask=False,
            mask=None,
            primary_box=None,
        )

    clamped_box = (cx1, cy1, cx2, cy2)

    # 5. 기존 마스크 검사
    if _is_valid_frame_mask(mask, frame_shape):

        if mask.dtype == np.bool_:
            binary_mask = mask

        else:
            binary_mask = np.empty(
                frame_shape,
                dtype=np.uint8,
            )

            np.greater(mask,0, out=binary_mask)

        has_overlap= _has_valid_mask_overlap(
            binary_mask,
            clamped_box,
            min_overlap_ratio,
        )

        return BodyRegionRequest(
            has_mask=has_overlap,
            mask= binary_mask.astype(np.uint8, copy=False) if has_overlap else None,
            primary_box= clamped_box,
        )


    # 6. 마스크가 없다면 박스를 이용해 대체 마스크 생성
    fallback_mask = np.zeros((height, width), dtype=np.uint8)
    fallback_mask[cy1:cy2, cx1:cx2] = 1

    # 7. 최종 결과 반환
    return BodyRegionRequest(
        has_mask=True,
        mask=fallback_mask,
        primary_box=clamped_box,
    )