import numpy as np

from pathlib import Path
from PIL import Image

def visualize_part_mask(
    image: np.ndarray,
    part_mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.5,
) -> np.ndarray:

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("잘못된 이미지 형태입니다")

    if image.shape[:2] != part_mask.shape:
        raise ValueError("이미지와 마스크의 크기가 다릅니다")

    if part_mask.dtype != np.bool_:
        raise ValueError("잘못된 마스크 자료형입니다")

    if not 0.0 <= alpha <= 1.0:
        raise ValueError("혼합 비율은 0과 1 사이여야 합니다")

    overlay = image.copy()

    overlay[part_mask] = (
        image[part_mask] * (1 - alpha)

        +

        np.array(color, dtype=np.float32) * alpha

    ).astype(np.uint8)

    return overlay

def visualize_part_masks(
    image: np.ndarray,
    part_masks: np.ndarray,
    part_names: list[str],
    output_dir: Path,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.5,
) -> list[Path]:

    if part_masks.ndim != 3:
        raise ValueError("잘못된 마스크 형태입니다")

    if part_masks.shape[0] != 19:
        raise ValueError("마스크 개수가 올바르지 않습니다")

    if len(part_names) != 19:
        raise ValueError("파츠 이름 개수가 올바르지 않습니다")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    saved_paths = []

    for part_index, part_name in enumerate(part_names):

        part_mask = part_masks[part_index]

        pixel_count = np.count_nonzero(part_mask)

        overlay = visualize_part_mask(
            image=image,
            part_mask=part_mask,
            color=color,
            alpha=alpha,
        )


        output_path = output_dir / f"{part_index:02d}_{part_name}.png"

        Image.fromarray(
            overlay,
        ).save(output_path)

        saved_paths.append(output_path)

        print(part_index, part_name, pixel_count)

    return saved_paths
