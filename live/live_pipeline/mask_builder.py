import numpy as np
from .types import Box


def build_person_mask(
    part_masks: np.ndarray,
) -> np.ndarray:

    if part_masks.ndim != 3:
        raise ValueError("잘못된 마스크 형태입니다")

    if part_masks.dtype != np.bool:
        raise ValueError("잘못된 마스크 자료형입니다")

    if part_masks.shape[0] != 19:
        raise ValueError("잘못된 마스크 개수입니다")

    height, width = part_masks.shape[1:]

    if height <= 0 or width <= 0:
        raise ValueError("잘못된 프레임 크기입니다")

    character_part_masks = part_masks[:-1]

    person_mask = np.any(
        character_part_masks,
        axis=0,
    )

    return person_mask

def build_hair_weights(
    hair_mask: np.ndarray,
    face_box: Box,
) -> np.ndarray:

    if hair_mask.ndim != 2:
        raise ValueError("잘못된 마스크 형태입니다")

    if hair_mask.dtype != np.bool:
        raise ValueError("잘못된 마스크 자료형입니다")

    height, width = hair_mask.shape

    if height <= 0 or width <= 0:
        raise ValueError("잘못된 프레임 크기입니다")

    x1, y1, x2, y2 = face_box

    if x1 < 0 or y1 < 0:
        raise ValueError("잘못된 얼굴 좌표입니다")

    if x2 > width or y2 > height:
        raise ValueError("얼굴 좌표가 프레임을 벗어났습니다")

    if x2 <= x1 or y2 <= y1:
        raise ValueError("잘못된 얼굴 크기입니다")

    face_width = x2 - x1

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    x_coords = np.arange(width, dtype=np.float32)
    y_coords = np.arange(height, dtype=np.float32)

    y_coords = y_coords[:, None]

    distance = np.hypot(
        x_coords - center_x,
        y_coords - center_y,
    )

    hair_weights = np.clip(
        (distance - face_width * 0.75)
        / (face_width * 1.5),
        0.0, 1.0
    )

    hair_weights *= hair_mask

    return hair_weights

def build_breath_weights(
    person_mask: np.ndarray,
    shoulder_x_coords: np.ndarray,
    bottom_x_coords: np.ndarray,
) -> np.ndarray:

    if person_mask.ndim != 2:
        raise ValueError("잘못된 마스크 형태입니다")

    if person_mask.dtype != np.bool:
        raise ValueError("잘못된 마스크 자료형입니다")

    height, width = person_mask.shape

    if height <= 0 or width <= 0:
        raise ValueError("잘못도니 프레임 크기입니다")

    if not 0 <= shoulder_x_coords < bottom_x_coords < width:
        raise ValueError("잘못된 신체 좌표입니다")

    