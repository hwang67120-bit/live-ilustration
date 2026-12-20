from .person_validator import box_area
from .types import Box, FrameShape, PersonCountAndLocation, PersonLocationResult


def center_distance(box: Box, frame_shape: FrameShape) -> float:
    """프레임 중심과 박스 중심 사이의 거리 제곱을 반환한다."""
    height, width = frame_shape
    x1, y1, x2, y2 = box
    dx = (x1 + x2 - width) / 2
    dy = (y1 + y2 - height) / 2
    return dx * dx + dy * dy


def select_primary_box(
    boxes: list[Box] | tuple[Box, ...],
    frame_shape: FrameShape,
    select_mode: str = "largest",
) -> PersonCountAndLocation:
    """검증을 통과한 박스 중 대표 인물을 선택하고 전체 목록을 보존한다."""
    valid_boxes = tuple(boxes)
    if select_mode == "center_primary":
        primary = min(
            valid_boxes,
            key=lambda box: center_distance(box, frame_shape),
            default=None,
        )
    elif select_mode == "largest":
        primary = max(valid_boxes, key=box_area, default=None)
    else:
        raise ValueError(f"지원하지 않는 선택 방식입니다: {select_mode}")

    return PersonCountAndLocation(
        person_count=len(valid_boxes),
        boxes=valid_boxes,
        primary_box=primary,
        select_mode=select_mode,
    )


def rep_person_selector(
    persons: list[PersonLocationResult] | tuple[PersonLocationResult, ...],
    frame_shape: FrameShape,
    select_mode: str = "largest",
) -> PersonLocationResult | None:

    if select_mode == "largest":
        return max(
            persons,
            key=lambda person: box_area(person.box),
            default=None,
        )

    elif select_mode == "center_primary":

        return min(

            persons,

            key=lambda person: center_distance(

                person.box,
                frame_shape,

            ),

            default=None,

        )

    else:
        raise ValueError(f"지원하지 않은 선택 방식입니다: {select_mode}")

